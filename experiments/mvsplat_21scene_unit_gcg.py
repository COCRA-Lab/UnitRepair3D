#!/usr/bin/env python3
"""Preregistered 21-scene Unit-GCG extension for MVSplat.

Uses exactly the fixed DL3DV prevalence manifest already used for DepthSplat,
with identical 2-view context, 0.5x/2x unit changes, and three deterministic
official target-view quantiles. Raw and dimensional modes are run in separate
processes. Third-party MVSplat source is never edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.run_mvsplat_gcg as H
import experiments.mvsplat_dimensional_render_all as MR
from src.reconstruction_contracts import full_mvsplat_plan
from src.unit_repair import install_repair

DATA = ROOT / "external_data" / "depthsplat" / "dl3dv_480p_test_large" / "test"
MANIFEST = ROOT / "experiments" / "dl3dv_prevalence_manifest.json"
PREREG = ROOT / "experiments" / "mvsplat_21scene_unit_gcg_prereg.json"
EVAL_INDEX = ROOT / "third_party" / "depthsplat" / "assets" / "dl3dv_start_0_distance_50_ctx_2v_video_0_50.json"
OUT_DIR = ROOT / "results" / "mvsplat_21scene"
IMAGE_SHAPE = (256, 448)
NEAR = 0.5
FAR = 200.0


def load_chunk_examples(chunk_name: str) -> dict[str, dict]:
    payload = torch.load(DATA / chunk_name, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        payload = [payload]
    out = {}
    for example in payload:
        key = example.get("key")
        if not isinstance(key, str):
            raise ValueError(f"example in {chunk_name} has no string key")
        out[key] = example
    return out


def scenes_for_chunk(chunk_name: str) -> list[str]:
    index = json.loads((DATA / "index.json").read_text())
    scenes = [scene for scene, fn in index.items() if fn == chunk_name]
    if len(scenes) != 3:
        raise ValueError(f"expected 3 scenes in {chunk_name}, got {len(scenes)}")
    return scenes


def pose_and_images(example: dict, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c2w, intrinsics = H.convert_poses(example["cameras"])
    images = torch.stack([H.decode(example["images"][int(i)]) for i in indices])
    images, intrinsics = H.rescale_and_crop(images, intrinsics[indices], IMAGE_SHAPE)
    return c2w[indices], intrinsics, images


def make_context(example: dict, scene: str) -> dict:
    official = json.loads(EVAL_INDEX.read_text())
    inds = torch.tensor(official[scene]["context"], dtype=torch.long)
    if inds.numel() != 2:
        raise ValueError(f"expected two context views for {scene}")
    ext, intr, images = pose_and_images(example, inds)
    return {
        "image": images[None],
        "intrinsics": intr[None],
        "extrinsics": ext[None],
        "near": torch.full((1, len(inds)), NEAR),
        "far": torch.full((1, len(inds)), FAR),
        "index": inds[None],
    }


def selected_targets(scene: str, context_indices: list[int]) -> list[int]:
    official = json.loads(EVAL_INDEX.read_text())
    context = set(context_indices)
    candidates = [int(x) for x in official[scene]["target"] if int(x) not in context]
    positions = [math.floor(q * (len(candidates) - 1)) for q in (0.25, 0.50, 0.75)]
    result = [candidates[p] for p in positions]
    if len(set(result)) != 3:
        raise ValueError(f"duplicate target selection for {scene}: {result}")
    return result


def make_target(example: dict, scene: str, context_indices: list[int]) -> dict:
    inds = torch.tensor(selected_targets(scene, context_indices), dtype=torch.long)
    ext, intr, images = pose_and_images(example, inds)
    return {
        "image": images[None],
        "intrinsics": intr[None],
        "extrinsics": ext[None],
        "near": torch.full((1, len(inds)), NEAR),
        "far": torch.full((1, len(inds)), FAR),
        "index": inds[None],
    }


def transform(batch: dict, scale: float) -> dict:
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    out["extrinsics"][..., :3, 3] *= scale
    out["near"] *= scale
    out["far"] *= scale
    return out


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.sqrt((candidate - reference).square().mean())
    den = torch.sqrt(reference.square().mean()).clamp_min(1e-12)
    return float((num / den).item())


def rgb_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    ref = reference.clamp(0, 1)
    cur = candidate.clamp(0, 1)
    per_target = []
    for i in range(ref.shape[1]):
        d = cur[:, i] - ref[:, i]
        mse = d.square().mean().clamp_min(1e-12)
        per_target.append({
            "mae": float(d.abs().mean().item()),
            "psnr": float((-10.0 * torch.log10(mse)).item()),
            "max_abs": float(d.abs().max().item()),
        })
    return {
        "rgb_mae_mean": sum(x["mae"] for x in per_target) / len(per_target),
        "rgb_mae_max_target": max(x["mae"] for x in per_target),
        "rgb_psnr_mean": sum(x["psnr"] for x in per_target) / len(per_target),
        "rgb_psnr_min_target": min(x["psnr"] for x in per_target),
        "rgb_max_abs": max(x["max_abs"] for x in per_target),
        "per_target": per_target,
    }


def run(args: argparse.Namespace) -> dict:
    prereg = json.loads(PREREG.read_text())
    frozen_scales = [float(x) for x in prereg["unit_scales"]]
    if args.output_namespace is None:
        scales = frozen_scales
        if args.scales is not None and [float(x) for x in args.scales] != scales:
            raise ValueError(f"scales must match preregistration exactly: {scales}")
        scale_protocol = "frozen_preregistered"
    else:
        if args.scales is None:
            raise ValueError("--output-namespace requires explicit --scales")
        scales = [float(x) for x in args.scales]
        if 1.0 in scales:
            raise ValueError("crossscale actions should exclude native scale 1.0")
        scale_protocol = (
            "isolated_manifest_extension"
            if scales == frozen_scales
            else "isolated_crossscale_extension"
        )
    manifest_path = MANIFEST if args.manifest is None else ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk} not in fixed manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scenes = scenes_for_chunk(args.chunk)
    examples = load_chunk_examples(args.chunk)
    if set(scenes) != set(examples):
        raise ValueError("chunk/index scene mismatch")

    encoder = H.make_encoder(device, 2)
    state = MR.UnitState()
    if args.mode == "dimensional":
        cleanup = MR.install_unit_wrapper(encoder, state)
    elif args.mode == "compiled":
        installed = install_repair(encoder, full_mvsplat_plan(encoder), lambda: state.a)
        cleanup = installed.close
    else:
        cleanup = None
    rows = []

    def infer(context_cpu: dict, scene: str):
        context = to_device(context_cpu, device)
        MR.set_state(state, context, args.mode in ("dimensional", "compiled"))
        dump = {}
        with torch.inference_mode():
            gaussians = encoder(
                context,
                global_step=300000,
                deterministic=True,
                visualization_dump=dump,
                scene_names=[scene],
            )
        return gaussians, dump["depth"], float(state.a)

    try:
        for scene in scenes:
            example = examples[scene]
            context = make_context(example, scene)
            context_indices = [int(x) for x in context["index"][0].tolist()]
            target = make_target(example, scene, context_indices)

            ref_g, ref_depth, a0 = infer(context, scene)
            with torch.inference_mode():
                ref_rgb = MR.render_all(ref_g, target, device, render_chunk=3)

            row = {
                "scene": scene,
                "chunk": args.chunk,
                "mode": args.mode,
                "views": 2,
                "context_indices": context_indices,
                "target_indices": [int(x) for x in target["index"][0].tolist()],
                "native_unit_ratio_a": a0,
                "scales": {},
            }

            for scale in scales:
                scaled_context = transform(context, scale)
                scaled_target = transform(target, scale)
                g, depth, a = infer(scaled_context, scene)
                with torch.inference_mode():
                    rgb = MR.render_all(g, scaled_target, device, render_chunk=3)
                metrics = {
                    "depth_rel_l2_after_undo": rel_l2(depth / scale, ref_depth),
                    "means_rel_l2_after_undo": rel_l2(g.means / scale, ref_g.means),
                    "cov_rel_l2_after_undo": rel_l2(g.covariances / (scale * scale), ref_g.covariances),
                    "opacity_rel_l2": rel_l2(g.opacities, ref_g.opacities),
                    "unit_ratio_a": a,
                    "expected_a": 1.0 / scale if args.mode in ("dimensional", "compiled") else 1.0,
                    **rgb_metrics(ref_rgb, rgb),
                }
                row["scales"][str(scale)] = metrics
                del g, depth, rgb

            rows.append(row)
            print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
            del ref_g, ref_depth, ref_rgb
            torch.cuda.empty_cache()
    finally:
        if cleanup is not None:
            cleanup()

    protocol_sha = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    result = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "protocol_sha256": protocol_sha,
            "manifest": str(manifest_path.relative_to(ROOT)),
            "chunk": args.chunk,
            "mode": args.mode,
            "scales": scales,
            "scale_protocol": scale_protocol,
            "frozen_preregistered_scales": frozen_scales,
            "output_namespace": args.output_namespace,
        },
        "rows": rows,
    }
    out_dir = OUT_DIR if args.output_namespace is None else ROOT / "results" / args.output_namespace / "mvsplat"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"mvsplat_{args.mode}_{args.chunk.removesuffix('.torch')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"RESULT_JSON={path}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", required=True)
    p.add_argument("--mode", choices=["raw", "dimensional", "compiled"], required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--scales", type=float, nargs="+", default=None)
    p.add_argument("--output-namespace", default=None, help="isolate manifest/scale extensions under results/<namespace>/mvsplat")
    p.add_argument("--manifest", default=None, help="repo-relative frozen manifest; defaults to the original 21-scene manifest")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

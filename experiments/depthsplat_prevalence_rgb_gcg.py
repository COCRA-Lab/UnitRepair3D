#!/usr/bin/env python3
"""Preregistered lightweight image-space Unit-GCG prevalence probe on DL3DV.

The 21 scenes/chunks are fixed in ``dl3dv_prevalence_manifest.json``.  Target
selection and decision thresholds are fixed in ``dl3dv_rgb_prevalence_prereg.json``
before the first run on these scenes.  Raw and dimensional modes should be run
in separate processes so the dimensional projective-warp patch cannot affect
raw results.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.depthsplat_prevalence_unit_gcg as P
import experiments.depthsplat_dimensional_render_all as D
import experiments.depthsplat_quality as Q
import experiments.run_depthsplat_gcg as H
from src.reconstruction_contracts import full_depthsplat_plan
from src.unit_repair import install_repair

PREREG = ROOT / "experiments" / "dl3dv_rgb_prevalence_prereg.json"
OUT_DIR = ROOT / "results" / "rgb_prevalence"


def selected_target_indices(scene: str, context_indices: list[int]) -> list[int]:
    official = json.loads(P.EVAL_INDEX.read_text())
    if scene not in official:
        raise KeyError(f"scene {scene} missing from official evaluation index")
    context = set(int(x) for x in context_indices)
    candidates = [int(x) for x in official[scene]["target"] if int(x) not in context]
    if len(candidates) < 3:
        raise ValueError(f"scene {scene} has only {len(candidates)} non-context targets")
    positions = [math.floor(q * (len(candidates) - 1)) for q in (0.25, 0.5, 0.75)]
    indices = [candidates[p] for p in positions]
    if len(set(indices)) != 3:
        raise ValueError(f"quantile selection duplicated targets for {scene}: {indices}")
    return indices


def make_target(example: dict, scene: str, context_indices: list[int]) -> dict:
    indices = selected_target_indices(scene, context_indices)
    inds = torch.tensor(indices, dtype=torch.long)
    c2w, intrinsics = H.convert_poses(example["cameras"])
    images = torch.stack([P.decode(example["images"][int(i)]) for i in inds])
    images, intrinsics = H.rescale_and_crop(
        images, intrinsics[inds], P.IMAGE_SHAPE, depths=None
    )
    return {
        "image": images[None],
        "intrinsics": intrinsics[None],
        "extrinsics": c2w[inds][None],
        "near": torch.full((1, len(inds)), P.REFERENCE_NEAR, dtype=torch.float32),
        "far": torch.full((1, len(inds)), P.REFERENCE_FAR, dtype=torch.float32),
        "index": inds[None],
    }


def per_target_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> list[dict[str, float]]:
    ref = reference.clamp(0, 1)
    cur = candidate.clamp(0, 1)
    rows = []
    for i in range(ref.shape[1]):
        delta = cur[:, i] - ref[:, i]
        mse = delta.square().mean().clamp_min(1e-12)
        rows.append(
            {
                "mae": float(delta.abs().mean().item()),
                "psnr": float((-10.0 * torch.log10(mse)).item()),
                "max_abs": float(delta.abs().max().item()),
            }
        )
    return rows


def aggregate(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, object]:
    rows = per_target_metrics(reference, candidate)
    return {
        "mae_mean": sum(x["mae"] for x in rows) / len(rows),
        "mae_max_target": max(x["mae"] for x in rows),
        "psnr_mean": sum(x["psnr"] for x in rows) / len(rows),
        "psnr_min_target": min(x["psnr"] for x in rows),
        "max_abs": max(x["max_abs"] for x in rows),
        "per_target": rows,
    }


def run_mode(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    prereg = json.loads(PREREG.read_text())
    frozen_scales = [float(x) for x in prereg["scales"]]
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

    manifest_path = P.MANIFEST if args.manifest is None else ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk} is not in preregistered manifest")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scenes = P.scenes_for_chunk(args.chunk)
    examples = P.load_chunk_examples(args.chunk)
    if set(scenes) != set(examples):
        raise ValueError("chunk/index scene mismatch")

    model = H.make_encoder(device)
    state = D.GaugeState()
    if args.mode == "dimensional":
        cleanup = D.install_dimensional_adapter(model, state)
    elif args.mode == "compiled":
        installed = install_repair(model, full_depthsplat_plan(model), lambda: state.a)
        cleanup = installed.close
    else:
        cleanup = None
    rows = []
    try:
        for scene in scenes:
            example = examples[scene]
            context_cpu = P.make_context(example, scene)
            context_indices = [int(x) for x in context_cpu["index"][0].tolist()]
            target_cpu = make_target(example, scene, context_indices)
            context = H.todev(context_cpu, device)
            target = H.todev(target_cpu, device)

            if args.mode in ("dimensional", "compiled"):
                D.set_unit_state(state, context)
            else:
                state.a = 1.0
            with torch.inference_mode():
                reference_pred = model(
                    context, global_step=0, deterministic=True, scene_names=[scene]
                )
                reference_render = Q.render_gaussians(
                    reference_pred["gaussians"], target, render_chunk=3
                )

            row = {
                "scene": scene,
                "chunk": args.chunk,
                "mode": args.mode,
                "views": 2,
                "context_indices": context_indices,
                "target_indices": [int(x) for x in target_cpu["index"][0].tolist()],
                "scales": {},
            }

            for scale in scales:
                scaled_context_cpu = H.transform(context_cpu, scale)
                scaled_target_cpu = H.transform(target_cpu, scale)
                scaled_context = H.todev(scaled_context_cpu, device)
                scaled_target = H.todev(scaled_target_cpu, device)
                if args.mode in ("dimensional", "compiled"):
                    D.set_unit_state(state, scaled_context)
                else:
                    state.a = 1.0
                with torch.inference_mode():
                    pred = model(
                        scaled_context,
                        global_step=0,
                        deterministic=True,
                        scene_names=[scene],
                    )
                    rendered = Q.render_gaussians(
                        pred["gaussians"], scaled_target, render_chunk=3
                    )
                metrics = aggregate(reference_render, rendered)
                metrics["unit_ratio_a"] = state.a
                metrics["expected_a"] = 1.0 / scale if args.mode in ("dimensional", "compiled") else 1.0
                row["scales"][str(scale)] = metrics
                del pred, rendered, scaled_context, scaled_target

            rows.append(row)
            print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
            del reference_pred, reference_render, context, target
            torch.cuda.empty_cache()
    finally:
        if cleanup is not None:
            cleanup()

    out = {
        "metadata": {
            "dataset": prereg["dataset"],
            "source_manifest": str(manifest_path.relative_to(ROOT)),
            "preregistration": str(PREREG.relative_to(ROOT)),
            "chunk": args.chunk,
            "mode": args.mode,
            "views": prereg["views"],
            "scales": scales,
            "target_selection": prereg["target_selection"],
            "thresholds": prereg["thresholds"] if args.output_namespace is None else None,
            "scale_protocol": scale_protocol,
            "frozen_preregistered_scales": frozen_scales,
            "output_namespace": args.output_namespace,
        },
        "rows": rows,
    }
    out_dir = OUT_DIR if args.output_namespace is None else ROOT / "results" / args.output_namespace / "depthsplat"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"depthsplat_{args.mode}_{args.chunk.removesuffix('.torch')}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RESULT_JSON={out_path}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", required=True)
    p.add_argument("--mode", choices=["raw", "dimensional", "compiled"], required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--scales", type=float, nargs="+", default=None)
    p.add_argument("--output-namespace", default=None, help="isolate manifest/scale extensions under results/<namespace>/depthsplat")
    p.add_argument("--manifest", default=None, help="repo-relative frozen manifest; defaults to the original 21-scene manifest")
    return p.parse_args()


if __name__ == "__main__":
    run_mode(parse_args())

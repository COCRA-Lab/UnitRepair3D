#!/usr/bin/env python3
"""Cross-dataset Unit-GCG for the released MVSplat DL3DV checkpoint on RE10K.

This is deliberately an out-of-domain metamorphic test, not a claim about
standard RE10K reconstruction quality.  The physical question is whether the
same frozen mapping gives a consistent result when only the numerical length
unit of the same RE10K scene is changed.

The two local RE10K scenes and their context/target views come from the official
DepthSplat/MVSplat-style evaluation index.  Near/far stay at the released
MVSplat DL3DV checkpoint convention (0.5/200) so native a=1 is exact; the passive
unit action scales camera translations, near and far together.
"""
from __future__ import annotations

import argparse
import json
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

DATA = ROOT / "external_data" / "depthsplat" / "re10k_720p_test_subset" / "test"
EVAL_INDEX = ROOT / "third_party" / "depthsplat" / "assets" / "evaluation_index_re10k.json"
OUT_DIR = ROOT / "results" / "mvsplat_re10k"
IMAGE_SHAPE = (256, 448)
NEAR = 0.5
FAR = 200.0


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def transform(batch: dict, scale: float) -> dict:
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    out["extrinsics"][..., :3, 3] *= float(scale)
    out["near"] *= float(scale)
    out["far"] *= float(scale)
    return out


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((candidate.float() - reference.float()).reshape(-1))
    den = torch.linalg.vector_norm(reference.float().reshape(-1)).clamp_min(1e-12)
    return float((num / den).item())


def rgb_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    ref = reference.clamp(0, 1)
    cur = candidate.clamp(0, 1)
    d = cur - ref
    mse = d.square().flatten(2).mean(-1).clamp_min(1e-12)
    mae = d.abs().flatten(2).mean(-1)
    psnr = -10.0 * torch.log10(mse)
    return {
        "rgb_mae_mean": float(mae.mean().item()),
        "rgb_mae_max_target": float(mae.max().item()),
        "rgb_psnr_mean": float(psnr.mean().item()),
        "rgb_psnr_min_target": float(psnr.min().item()),
        "rgb_max_abs": float(d.abs().max().item()),
    }


def make_views(example: dict, indices: list[int]) -> dict:
    inds = torch.tensor(indices, dtype=torch.long)
    c2w, intrinsics = H.convert_poses(example["cameras"])
    images = torch.stack([H.decode(example["images"][int(i)]) for i in inds])
    images, intrinsics = H.rescale_and_crop(images, intrinsics[inds], IMAGE_SHAPE)
    return {
        "image": images[None],
        "intrinsics": intrinsics[None],
        "extrinsics": c2w[inds][None],
        "near": torch.full((1, len(inds)), NEAR, dtype=torch.float32),
        "far": torch.full((1, len(inds)), FAR, dtype=torch.float32),
        "index": inds[None],
    }


def load_scene(scene_index: int):
    index = json.loads((DATA / "index.json").read_text())
    scene = list(index)[scene_index]
    example = torch.load(DATA / index[scene], map_location="cpu", weights_only=False)[0]
    if example["key"] != scene:
        raise RuntimeError("RE10K index/example key mismatch")
    evaluation = json.loads(EVAL_INDEX.read_text())[scene]
    return scene, make_views(example, evaluation["context"]), make_views(example, evaluation["target"])


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scene, context, target = load_scene(args.scene_index)
    encoder = H.make_encoder(device, 2)
    state = MR.UnitState()
    installed = None
    if args.mode == "compiled":
        installed = install_repair(encoder, full_mvsplat_plan(encoder), lambda: state.a)

    def infer(batch_cpu: dict):
        batch = to_device(batch_cpu, device)
        MR.set_state(state, batch, args.mode == "compiled")
        dump = {}
        with torch.inference_mode():
            gaussians = encoder(
                batch,
                global_step=300000,
                deterministic=True,
                visualization_dump=dump,
                scene_names=[scene],
            )
        return gaussians, dump["depth"], float(state.a)

    try:
        ref_g, ref_depth, native_a = infer(context)
        with torch.inference_mode():
            ref_rgb = MR.render_all(ref_g, target, device, render_chunk=args.render_chunk)
        rows = {}
        for scale in args.scales:
            scaled_context = transform(context, scale)
            scaled_target = transform(target, scale)
            g, depth, a = infer(scaled_context)
            with torch.inference_mode():
                rgb = MR.render_all(g, scaled_target, device, render_chunk=args.render_chunk)
            metrics = {
                "depth_rel_l2_after_undo": rel_l2(depth / scale, ref_depth),
                "means_rel_l2_after_undo": rel_l2(g.means / scale, ref_g.means),
                "cov_rel_l2_after_undo": rel_l2(g.covariances / (scale * scale), ref_g.covariances),
                "opacity_rel_l2": rel_l2(g.opacities, ref_g.opacities),
                "unit_ratio_a": a,
                "expected_a": 1.0 / scale if args.mode == "compiled" else 1.0,
                **rgb_metrics(ref_rgb, rgb),
            }
            rows[str(float(scale))] = metrics
            print(json.dumps({"event": "scale", "scene": scene, "mode": args.mode, "scale": scale, **metrics}, sort_keys=True), flush=True)
            del g, depth, rgb

        result = {
            "metadata": {
                "model": "released MVSplat DL3DV checkpoint",
                "dataset": "local two-scene RE10K 720p test subset",
                "protocol": "cross-dataset/OOD metamorphic test; not a standard RE10K quality claim",
                "scene_index": args.scene_index,
                "scene": scene,
                "mode": args.mode,
                "context_indices": context["index"].tolist(),
                "target_indices": target["index"].tolist(),
                "near": NEAR,
                "far": FAR,
                "native_unit_ratio_a": native_a,
                "scales": [float(x) for x in args.scales],
            },
            "scales": rows,
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / f"mvsplat_re10k_{args.mode}_scene{args.scene_index}.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"RESULT_JSON={out}", flush=True)
        return result
    finally:
        if installed is not None:
            installed.close()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["raw", "compiled"], required=True)
    ap.add_argument("--scene-index", type=int, choices=[0, 1], required=True)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--render-chunk", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse_args())

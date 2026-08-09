#!/usr/bin/env python3
"""Preregistered MVSplat causal mechanism confirmation on the fixed 21 scenes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.run_mvsplat_gcg as H
import experiments.mvsplat_dimensional_render_all as MR
import experiments.mvsplat_21scene_unit_gcg as P

PREREG = ROOT / "experiments" / "mvsplat_mechanism_confirmation_prereg.json"
OUT_DIR = ROOT / "results" / "mvsplat_mechanism_21scene"


def install_partial(enc, state: MR.UnitState, mode: str):
    handles = []
    cleanup_actions = []
    if mode == "refiner_only":
        disparity_channel = 3 + enc.cfg.depth_unet_feat_dim
        gpp = enc.cfg.gaussians_per_pixel

        def refine_pre(_module, inputs):
            (x,) = inputs
            y = x.clone()
            y[:, disparity_channel : disparity_channel + 1] /= state.a
            return (y,)

        def disparity_post(_module, _inputs, output):
            y = output.clone()
            y[:, :gpp] *= state.a
            return y

        handles.append(enc.depth_predictor.refine_unet.register_forward_pre_hook(refine_pre))
        handles.append(enc.depth_predictor.to_disparity.register_forward_hook(disparity_post))
    elif mode == "warp_only":
        import src.model.encoder.costvolume.depth_predictor_multiview as depth_module
        original_warp = depth_module.warp_with_pose_depth_candidates

        def dimensional_warp(feature1, intrinsics, pose, depth, clamp_min_depth=1e-3, warp_padding_mode="zeros"):
            return original_warp(
                feature1, intrinsics, pose, depth,
                clamp_min_depth=clamp_min_depth / state.a,
                warp_padding_mode=warp_padding_mode,
            )

        depth_module.warp_with_pose_depth_candidates = dimensional_warp
        cleanup_actions.append(lambda: setattr(depth_module, "warp_with_pose_depth_candidates", original_warp))
    else:
        raise ValueError(mode)

    def cleanup():
        for handle in handles:
            handle.remove()
        for action in cleanup_actions:
            action()
    return cleanup


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.sqrt((candidate - reference).square().mean())
    den = torch.sqrt(reference.square().mean()).clamp_min(1e-12)
    return float((num / den).item())


def run(args):
    protocol = json.loads(PREREG.read_text())
    manifest = json.loads(P.MANIFEST.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"{args.chunk} not in fixed manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    scenes = P.scenes_for_chunk(args.chunk)
    examples = P.load_chunk_examples(args.chunk)
    encoder = H.make_encoder(device, 2)
    state = MR.UnitState()
    cleanup = install_partial(encoder, state, args.mode)
    rows = []

    def infer(context_cpu, scene):
        context = P.to_device(context_cpu, device)
        MR.set_state(state, context, True)
        dump = {}
        with torch.inference_mode():
            gaussians = encoder(
                context, global_step=300000, deterministic=True,
                visualization_dump=dump, scene_names=[scene],
            )
        return gaussians, dump["depth"], float(state.a)

    try:
        for scene in scenes:
            example = examples[scene]
            context = P.make_context(example, scene)
            context_indices = [int(x) for x in context["index"][0].tolist()]
            target = P.make_target(example, scene, context_indices)
            ref_g, ref_depth, a0 = infer(context, scene)
            with torch.inference_mode():
                ref_rgb = MR.render_all(ref_g, target, device, render_chunk=3)

            row = {
                "scene": scene, "chunk": args.chunk, "mode": args.mode,
                "context_indices": context_indices,
                "target_indices": [int(x) for x in target["index"][0].tolist()],
                "native_unit_ratio_a": a0, "scales": {},
            }
            for scale in [float(x) for x in protocol["unit_scales"]]:
                scaled_context = P.transform(context, scale)
                scaled_target = P.transform(target, scale)
                g, depth, a = infer(scaled_context, scene)
                with torch.inference_mode():
                    rgb = MR.render_all(g, scaled_target, device, render_chunk=3)
                row["scales"][str(scale)] = {
                    "depth_rel_l2_after_undo": rel_l2(depth / scale, ref_depth),
                    "means_rel_l2_after_undo": rel_l2(g.means / scale, ref_g.means),
                    "cov_rel_l2_after_undo": rel_l2(g.covariances / (scale * scale), ref_g.covariances),
                    "opacity_rel_l2": rel_l2(g.opacities, ref_g.opacities),
                    "unit_ratio_a": a,
                    **P.rgb_metrics(ref_rgb, rgb),
                }
                del g, depth, rgb
            rows.append(row)
            print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
            del ref_g, ref_depth, ref_rgb
            torch.cuda.empty_cache()
    finally:
        cleanup()

    result = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "protocol_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
            "chunk": args.chunk, "mode": args.mode,
        },
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = args.chunk.removesuffix(".torch")
    path = OUT_DIR / f"mvsplat_{args.mode}_{stem}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"RESULT_JSON={path}", flush=True)


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--chunk",required=True)
    p.add_argument("--mode",choices=["refiner_only","warp_only"],required=True)
    p.add_argument("--device",default="cuda:0")
    return p.parse_args()

if __name__ == "__main__":
    run(parse_args())

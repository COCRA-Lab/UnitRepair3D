#!/usr/bin/env python3
"""Paired 4/6-view portability test for declarative UnitRepair contracts.

The protocol is prospectively frozen in ``multiview_compiler_portability_prereg.json``.
Each process evaluates one released model, one fixed local DL3DV scene, and one
context-view count. Raw passive-unit cases are measured first. The unchanged
JSON-spec repair plan is then installed in the same process, exact native
identity is checked against the pre-install output, and the same scale cases are
re-evaluated with the compiler active.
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

PREREG = ROOT / "experiments" / "multiview_compiler_portability_prereg.json"
OUT_DIR = ROOT / "results" / "multiview_compiler_portability"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((candidate.float() - reference.float()).reshape(-1))
    den = torch.linalg.vector_norm(reference.float().reshape(-1)).clamp_min(1e-12)
    return float((num / den).item())


def max_abs(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float((candidate.float() - reference.float()).abs().max().item())


def rgb_mae(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float((candidate.float().clamp(0, 1) - reference.float().clamp(0, 1)).abs().mean().item())


def selected_targets(official: dict, context_indices: list[int]) -> list[int]:
    context = set(int(x) for x in context_indices)
    candidates = [int(x) for x in official["target"] if int(x) not in context]
    positions = [math.floor(q * (len(candidates) - 1)) for q in (0.25, 0.50, 0.75)]
    result = [candidates[p] for p in positions]
    if len(result) != 3 or len(set(result)) != 3:
        raise RuntimeError(f"invalid target quantile selection: {result}")
    return result


def load_target(H, scene: str, views: int, model_name: str) -> dict:
    root = H.DS / "datasets" / "dl3dv_960p_test_subset" / "test"
    index = json.loads((root / "index.json").read_text())
    example = torch.load(root / index[scene], map_location="cpu", weights_only=False)[0]
    if example.get("key") != scene:
        raise RuntimeError("scene/index payload mismatch")
    official = json.loads(
        (H.DS / f"assets/dl3dv_start_0_distance_50_ctx_{views}v_video_0_50.json").read_text()
    )[scene]
    context_indices = [int(x) for x in official["context"]]
    indices = selected_targets(official, context_indices)
    inds = torch.tensor(indices, dtype=torch.long)
    c2w, intrinsics = H.convert_poses(example["cameras"])
    images = torch.stack([H.decode(example["images"][int(i)]) for i in inds])
    if model_name == "depthsplat":
        images, intrinsics = H.rescale_and_crop(images, intrinsics[inds], (256, 448), depths=None)
    else:
        images, intrinsics = H.rescale_and_crop(images, intrinsics[inds], (256, 448))
    return {
        "image": images[None],
        "intrinsics": intrinsics[None],
        "extrinsics": c2w[inds][None],
        "near": torch.full((1, len(inds)), 0.5, dtype=torch.float32),
        "far": torch.full((1, len(inds)), 200.0, dtype=torch.float32),
        "index": inds[None],
    }


def scale_metrics(g, depth, rgb, ref_g, ref_depth, ref_rgb, scale: float) -> dict:
    return {
        "rgb_mae": rgb_mae(rgb, ref_rgb),
        "depth_rel_l2_after_undo": rel_l2(depth / scale, ref_depth),
        "means_rel_l2_after_undo": rel_l2(g.means / scale, ref_g.means),
        "cov_rel_l2_after_undo": rel_l2(g.covariances / (scale * scale), ref_g.covariances),
        "opacity_rel_l2": rel_l2(g.opacities, ref_g.opacities),
    }


def native_diffs(g, depth, rgb, ref_g, ref_depth, ref_rgb) -> dict:
    return {
        "depth_max_abs": max_abs(depth, ref_depth),
        "means_max_abs": max_abs(g.means, ref_g.means),
        "cov_max_abs": max_abs(g.covariances, ref_g.covariances),
        "opacity_max_abs": max_abs(g.opacities, ref_g.opacities),
        "rgb_max_abs": max_abs(rgb, ref_rgb),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat"], required=True)
    ap.add_argument("--scene-index", type=int, choices=[0, 1], required=True)
    ap.add_argument("--views", type=int, choices=[4, 6], required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    prereg = json.loads(PREREG.read_text())
    if args.scene_index not in prereg["scene_indices"] or args.views not in prereg["context_views"]:
        raise ValueError("requested case is outside the frozen protocol")
    scales = [float(x) for x in prereg["unit_scales"]]
    thresholds = prereg["thresholds_reused_without_retuning"][args.model]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    # Import the released-model harness before the local ``src`` compiler, as
    # both upstream repositories expose their own top-level ``src`` namespace.
    if args.model == "depthsplat":
        import experiments.run_depthsplat_gcg as H
        import experiments.depthsplat_quality as Q
        from src.reconstruction_contracts import full_depthsplat_plan
        from src.unit_repair import install_repair

        scene, context_cpu = H.load_context(args.scene_index, args.views)
        target_cpu = load_target(H, scene, args.views, args.model)
        model = H.make_encoder(device)
        spec_path = ROOT / "specs" / "depthsplat.json"
        plan = full_depthsplat_plan(model)

        def infer(batch_cpu: dict):
            batch = H.todev(batch_cpu, device)
            with torch.inference_mode():
                pred = model(batch, global_step=0, deterministic=True, scene_names=[scene])
                rgb = Q.render_gaussians(pred["gaussians"], H.todev(target_cpu, device), render_chunk=3)
            return pred["gaussians"], pred["depths"], rgb

        def render_scaled_target(g, scaled_target_cpu: dict):
            with torch.inference_mode():
                return Q.render_gaussians(g, H.todev(scaled_target_cpu, device), render_chunk=3)

    else:
        import experiments.run_mvsplat_gcg as H
        import experiments.mvsplat_dimensional_render_all as MR
        from src.reconstruction_contracts import full_mvsplat_plan
        from src.unit_repair import install_repair

        scene, context_cpu = H.load_context(args.scene_index, args.views)
        target_cpu = load_target(H, scene, args.views, args.model)
        model = H.make_encoder(device, args.views)
        spec_path = ROOT / "specs" / "mvsplat.json"
        plan = full_mvsplat_plan(model)

        def infer(batch_cpu: dict):
            dump = {}
            with torch.inference_mode():
                g = model(
                    H.todev(batch_cpu, device),
                    global_step=300000,
                    deterministic=True,
                    visualization_dump=dump,
                    scene_names=[scene],
                )
                rgb = MR.render_all(g, target_cpu, device, render_chunk=3)
            return g, dump["depth"], rgb

        def render_scaled_target(g, scaled_target_cpu: dict):
            with torch.inference_mode():
                return MR.render_all(g, scaled_target_cpu, device, render_chunk=3)

    spec_sha_before = sha256(spec_path)
    state = {"a": 1.0}

    # Released native reference and raw passive-unit cases are measured before
    # installing any repair wrapper.
    ref_g, ref_depth, ref_rgb = infer(context_cpu)
    raw = {}
    for scale in scales:
        scaled_context = H.transform(context_cpu, scale)
        scaled_target = H.transform(target_cpu, scale)
        g, depth, _ = infer(scaled_context)
        rgb = render_scaled_target(g, scaled_target)
        metrics = scale_metrics(g, depth, rgb, ref_g, ref_depth, ref_rgb, scale)
        metrics["raw_rgb_failure"] = metrics["rgb_mae"] > float(thresholds["raw_rgb_failure_mae_gt"])
        raw[str(scale)] = metrics
        del g, depth, rgb

    installed = install_repair(model, plan, lambda: state["a"])
    try:
        state["a"] = 1.0
        native_g, native_depth, native_rgb = infer(context_cpu)
        identity = native_diffs(native_g, native_depth, native_rgb, ref_g, ref_depth, ref_rgb)
        identity_exact = all(v == 0.0 for v in identity.values())

        compiled = {}
        for scale in scales:
            scaled_context = H.transform(context_cpu, scale)
            scaled_target = H.transform(target_cpu, scale)
            state["a"] = 1.0 / scale
            g, depth, _ = infer(scaled_context)
            rgb = render_scaled_target(g, scaled_target)
            metrics = scale_metrics(g, depth, rgb, ref_g, ref_depth, ref_rgb, scale)
            metrics["unit_ratio_a"] = state["a"]
            metrics["expected_a"] = 1.0 / scale
            metrics["compiled_rgb_success"] = metrics["rgb_mae"] < float(thresholds["compiled_rgb_success_mae_lt"])
            if args.model == "mvsplat":
                metrics["compiled_geometry_success"] = (
                    metrics["depth_rel_l2_after_undo"] < float(thresholds["compiled_depth_rel_l2_lt"])
                    and metrics["means_rel_l2_after_undo"] < float(thresholds["compiled_means_rel_l2_lt"])
                    and metrics["cov_rel_l2_after_undo"] < float(thresholds["compiled_cov_rel_l2_lt"])
                )
            compiled[str(scale)] = metrics
            del g, depth, rgb
    finally:
        installed.close()

    spec_sha_after = sha256(spec_path)
    checks = {
        "spec_hash_unchanged": spec_sha_before == spec_sha_after,
        "native_identity_exact": identity_exact,
        "all_raw_rgb_fail": all(x["raw_rgb_failure"] for x in raw.values()),
        "all_compiled_rgb_pass": all(x["compiled_rgb_success"] for x in compiled.values()),
    }
    if args.model == "mvsplat":
        checks["all_compiled_geometry_pass"] = all(x["compiled_geometry_success"] for x in compiled.values())
    checks["all_pass"] = all(checks.values())

    result = {
        "metadata": {
            "model": args.model,
            "scene_index": args.scene_index,
            "scene": scene,
            "views": args.views,
            "context_indices": [int(x) for x in context_cpu["index"][0].tolist()],
            "target_indices": [int(x) for x in target_cpu["index"][0].tolist()],
            "scales": scales,
            "preregistration": str(PREREG.relative_to(ROOT)),
            "spec": str(spec_path.relative_to(ROOT)),
            "spec_sha256_before": spec_sha_before,
            "spec_sha256_after": spec_sha_after,
            "plan_conversion_count": len(plan.identity_certificate()["conversions"]),
            "thresholds_reused_without_retuning": thresholds,
        },
        "native_identity": identity,
        "raw": raw,
        "compiled": compiled,
        "checks": checks,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.model}_scene{args.scene_index}_{args.views}v.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "result": str(out),
        "model": args.model,
        "scene": scene,
        "views": args.views,
        "checks": checks,
        "raw_rgb_mae": {k: v["rgb_mae"] for k, v in raw.items()},
        "compiled_rgb_mae": {k: v["rgb_mae"] for k, v in compiled.items()},
        "native_identity": identity,
    }, indent=2), flush=True)
    if not checks["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

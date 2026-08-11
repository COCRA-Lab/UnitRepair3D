#!/usr/bin/env python3
"""Real-checkpoint benchmark for an internal physical-unit ABI mismatch."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.unit_abi import link_tensor_units  # noqa: E402

PROTOCOL = ROOT / "experiments" / "internal_unit_abi_fault_protocol.json"
LOCKED_PROTOCOL_SHA = "e8ca6913265d5cea613c96f2e324e06db3d4df2c1cd118885b1883920924ab5e"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((candidate.float() - reference.float()).reshape(-1))
    den = torch.linalg.vector_norm(reference.float().reshape(-1)).clamp_min(1e-12)
    return float((num / den).item())


def rgb_mae(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float((candidate.clamp(0, 1) - reference.clamp(0, 1)).abs().mean().item())


@contextmanager
def internal_channel_abi(module, *, channel: int, exponent: int, source_over_target: float, link: bool):
    """Simulate a source ABI switch, optionally linking it back to the sink ABI."""
    original = module.forward
    source_factor = float(source_over_target) ** (-int(exponent))

    def wrapped(x, *args, **kwargs):
        y = x.clone()
        y[:, channel : channel + 1] *= source_factor
        if link:
            y[:, channel : channel + 1] = link_tensor_units(
                y[:, channel : channel + 1],
                exponent=exponent,
                source_unit_over_target_unit=source_over_target,
            )
        return original(y, *args, **kwargs)

    module.forward = wrapped
    try:
        yield
    finally:
        module.forward = original


def run_depthsplat(pre, device):
    import depthsplat_prevalence_unit_gcg as P
    import depthsplat_prevalence_rgb_gcg as RGB
    import depthsplat_quality as Q
    import run_depthsplat_gcg as H

    chunk = pre["scene"]["chunk"]
    scene = pre["scene"]["key"]
    ex = P.load_chunk_examples(chunk)[scene]
    context = P.make_context(ex, scene)
    target = RGB.make_target(ex, scene, [int(x) for x in context["index"][0]])
    model = H.make_encoder(device)

    def infer(ctx):
        with torch.inference_mode():
            return model(H.todev(ctx, device), global_step=0, deterministic=True, scene_names=[scene])

    def render(out, tgt):
        with torch.inference_mode():
            return Q.render_gaussians(out["gaussians"], H.todev(tgt, device), render_chunk=3)

    ref = infer(context)
    ref_rgb = render(ref, target)

    def metrics(out, rgb, external_scale):
        s = float(external_scale)
        return {
            "rgb_mae": rgb_mae(rgb, ref_rgb),
            "depth_rel_l2_after_undo": rel_l2(out["depths"] / s, ref["depths"]),
            "means_rel_l2_after_undo": rel_l2(out["gaussians"].means / s, ref["gaussians"].means),
            "cov_rel_l2_after_undo": rel_l2(out["gaussians"].covariances / (s * s), ref["gaussians"].covariances),
        }

    source_over_target = float(pre["source_unit_over_checkpoint_unit"])
    rows = {}
    with internal_channel_abi(model.gaussian_regressor, channel=3, exponent=1,
                              source_over_target=source_over_target, link=False):
        for s in pre["global_compensation_scales"]:
            try:
                ctx = H.transform(context, float(s))
                tgt = H.transform(target, float(s))
                out = infer(ctx); rgb = render(out, tgt)
                rows[str(s)] = {"status": "ok", **metrics(out, rgb, float(s))}
            except Exception as exc:
                rows[str(s)] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    with internal_channel_abi(model.gaussian_regressor, channel=3, exponent=1,
                              source_over_target=source_over_target, link=True):
        linked = infer(context); linked_rgb = render(linked, target)
    linked_metrics = metrics(linked, linked_rgb, 1.0)

    ok = [r for r in rows.values() if r["status"] == "ok"]
    best = min(ok, key=lambda r: max(r[k] for k in ("rgb_mae", "depth_rel_l2_after_undo", "means_rel_l2_after_undo", "cov_rel_l2_after_undo")))
    best_scale = next(k for k,v in rows.items() if v is best)
    return {
        "model": "DepthSplat",
        "interface": "gaussian_regressor input channel 3",
        "source_numeric_fault_factor": source_over_target ** -1,
        "global_compensation": rows,
        "best_global_scale_on_frozen_grid": best_scale,
        "best_global_metrics": best,
        "local_link_metrics": linked_metrics,
        "local_link_all_le_1e-5": all(v <= 1e-5 for v in linked_metrics.values()),
    }


def run_mvsplat(pre, device):
    import mvsplat_21scene_unit_gcg as R
    import mvsplat_dimensional_render_all as MR
    import run_mvsplat_gcg as H

    chunk = pre["scene"]["chunk"]
    scene = pre["scene"]["key"]
    ex = R.load_chunk_examples(chunk)[scene]
    context = R.make_context(ex, scene)
    target = R.make_target(ex, scene, [int(x) for x in context["index"][0]])
    model = H.make_encoder(device, 2)
    channel = 3 + int(model.cfg.depth_unet_feat_dim)

    def infer(ctx):
        dump = {}
        with torch.inference_mode():
            g = model(R.to_device(ctx, device), global_step=300000, deterministic=True,
                      visualization_dump=dump, scene_names=[scene])
        return g, dump["depth"]

    def render(g, tgt):
        with torch.inference_mode():
            return MR.render_all(g, tgt, device, render_chunk=3)

    ref_g, ref_depth = infer(context)
    ref_rgb = render(ref_g, target)

    def metrics(g, depth, rgb, external_scale):
        s = float(external_scale)
        return {
            "rgb_mae": rgb_mae(rgb, ref_rgb),
            "depth_rel_l2_after_undo": rel_l2(depth / s, ref_depth),
            "means_rel_l2_after_undo": rel_l2(g.means / s, ref_g.means),
            "cov_rel_l2_after_undo": rel_l2(g.covariances / (s * s), ref_g.covariances),
        }

    source_over_target = float(pre["source_unit_over_checkpoint_unit"])
    rows = {}
    with internal_channel_abi(model.depth_predictor.refine_unet, channel=channel, exponent=-1,
                              source_over_target=source_over_target, link=False):
        for s in pre["global_compensation_scales"]:
            try:
                ctx = R.transform(context, float(s)); tgt = R.transform(target, float(s))
                g, depth = infer(ctx); rgb = render(g, tgt)
                rows[str(s)] = {"status": "ok", **metrics(g, depth, rgb, float(s))}
            except Exception as exc:
                rows[str(s)] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    with internal_channel_abi(model.depth_predictor.refine_unet, channel=channel, exponent=-1,
                              source_over_target=source_over_target, link=True):
        linked_g, linked_depth = infer(context); linked_rgb = render(linked_g, target)
    linked_metrics = metrics(linked_g, linked_depth, linked_rgb, 1.0)

    ok = [r for r in rows.values() if r["status"] == "ok"]
    best = min(ok, key=lambda r: max(r[k] for k in ("rgb_mae", "depth_rel_l2_after_undo", "means_rel_l2_after_undo", "cov_rel_l2_after_undo")))
    best_scale = next(k for k,v in rows.items() if v is best)
    return {
        "model": "MVSplat",
        "interface": f"depth_predictor.refine_unet input channel {channel}",
        "source_numeric_fault_factor": source_over_target ** 1,
        "global_compensation": rows,
        "best_global_scale_on_frozen_grid": best_scale,
        "best_global_metrics": best,
        "local_link_metrics": linked_metrics,
        "local_link_all_le_1e-5": all(v <= 1e-5 for v in linked_metrics.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat", "all"], default="all")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if sha256(PROTOCOL) != LOCKED_PROTOCOL_SHA:
        raise RuntimeError("internal ABI fault protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device); torch.cuda.set_device(device)
    torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    models = [args.model] if args.model != "all" else ["depthsplat", "mvsplat"]
    for model in models:
        result = run_depthsplat(pre, device) if model == "depthsplat" else run_mvsplat(pre, device)
        payload = {
            "metadata": {
                "protocol": str(PROTOCOL.relative_to(ROOT)),
                "protocol_sha256": LOCKED_PROTOCOL_SHA,
                "scene": pre["scene"],
                "source_unit_over_checkpoint_unit": pre["source_unit_over_checkpoint_unit"],
                "claim_boundary": pre["claim_boundary"],
            },
            **result,
        }
        out = ROOT / "results" / f"internal_unit_abi_fault_{model}.json"
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps({
            "result": str(out),
            "model": result["model"],
            "best_global_scale": result["best_global_scale_on_frozen_grid"],
            "best_global_metrics": result["best_global_metrics"],
            "local_link_metrics": result["local_link_metrics"],
            "local_link_all_le_1e-5": result["local_link_all_le_1e-5"],
        }, indent=2), flush=True)

if __name__ == "__main__":
    main()

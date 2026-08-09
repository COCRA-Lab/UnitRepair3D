"""Zero-training scale/translation canonicalization probe for DepthSplat.

This is a kill-test for the learned SoftGauge hypothesis.  We first map every
context set to a deterministic camera gauge using the view-set centroid and RMS
camera extent, run the *unchanged* pretrained DepthSplat encoder, then map depth
and Gaussian geometry back to the input world gauge.

Under x' = s x + t this wrapper is equivariant by construction.  We report both
(1) the residual GCG and (2) intervention drift relative to the vanilla encoder,
so a mathematically trivial but destructive normalization is not mistaken for a
useful method.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from run_depthsplat_gcg import load_context, make_encoder, summarize, todev, transform  # noqa: E402


def canonicalize(context: dict, target_extent: float = 2.2, eps: float = 1e-8):
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in context.items()}
    centers = out["extrinsics"][..., :3, 3]  # [B,V,3]
    anchor = centers.mean(dim=1)  # [B,3]
    centered = centers - anchor[:, None]
    extent = torch.sqrt(centered.square().sum(dim=-1).mean(dim=1)).clamp_min(eps)  # [B]
    factor = torch.as_tensor(target_extent, dtype=centers.dtype, device=centers.device) / extent
    out["extrinsics"][..., :3, 3] = centered * factor[:, None, None]
    out["near"] = out["near"] * factor[:, None]
    out["far"] = out["far"] * factor[:, None]
    return out, anchor, factor, extent


def restore(output: dict, anchor: torch.Tensor, factor: torch.Tensor):
    # Encoder output tensors are on GPU; gauge statistics arrive on CPU here.
    g = output["gaussians"]
    f = factor.to(g.means.device, g.means.dtype)
    a = anchor.to(g.means.device, g.means.dtype)
    depth = output["depths"] / f[:, None, None, None]
    means = g.means / f[:, None, None] + a[:, None, :]
    cov = g.covariances / (f[:, None, None, None] ** 2)
    # Preserve the exact DepthSplat dataclass type.
    g_out = type(g)(means, cov, g.harmonics, g.opacities)
    return {"depths": depth, "gaussians": g_out}


def rel2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.sqrt((a - b).square().mean())
        / torch.sqrt(b.square().mean()).clamp_min(1e-12)
    )


def intervention_drift(raw: dict, canon: dict) -> dict[str, float]:
    r, c = raw["gaussians"], canon["gaussians"]
    return {
        "depth_rel_l2": rel2(canon["depths"], raw["depths"]),
        "means_rel_l2": rel2(c.means, r.means),
        "cov_rel_l2": rel2(c.covariances, r.covariances),
        "opacity_rel_l2": rel2(c.opacities, r.opacities),
        "harmonics_rel_l2": rel2(c.harmonics, r.harmonics),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2, choices=[2, 4, 6])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target-extent", type=float, default=2.2)
    ap.add_argument("--scales", type=float, nargs="*", default=[0.8, 1.25])
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(args.device)
    scene, context = load_context(args.scene_index, args.views)
    encoder = make_encoder(dev)

    def run_raw(x):
        with torch.inference_mode():
            return encoder(todev(x, dev), global_step=0, deterministic=True, scene_names=[scene])

    def run_canon(x):
        xc, anchor, factor, extent = canonicalize(x, args.target_extent)
        with torch.inference_mode():
            y = encoder(todev(xc, dev), global_step=0, deterministic=True, scene_names=[scene])
        return restore(y, anchor, factor), float(extent.item()), float(factor.item())

    raw_ref = run_raw(context)
    can_ref, extent, factor = run_canon(context)
    print(json.dumps({
        "event": "setup",
        "scene": scene,
        "views": args.views,
        "target_extent": args.target_extent,
        "raw_extent": extent,
        "canonical_factor": factor,
        "intervention_drift": intervention_drift(raw_ref, can_ref),
    }, sort_keys=True), flush=True)

    t = (5.0, -3.0, 2.0)
    got, _, _ = run_canon(transform(context, 1.0, t))
    print(json.dumps({
        "event": "result", "kind": "translation", "scale": 1.0,
        "translation": t, **summarize(can_ref, got, 1.0, t),
    }, sort_keys=True), flush=True)

    for s in args.scales:
        got, _, _ = run_canon(transform(context, s))
        print(json.dumps({
            "event": "result", "kind": "scale", "scale": s,
            "translation": [0, 0, 0], **summarize(can_ref, got, s, (0, 0, 0)),
        }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

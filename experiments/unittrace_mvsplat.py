#!/usr/bin/env python3
"""Automatic runtime length-exponent trace through MVSplat."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import run_mvsplat_gcg as H  # noqa: E402
from src.unit_trace import expected_exponent_gap, fit_length_exponent  # noqa: E402

REF_INV_SPAN = 1.0 / 0.5 - 1.0 / 200.0
EXPECTED = {
    "coarse_disparity": -1,
    "match_confidence": 0,
    "refine_feature": 0,
    "delta_disparity": -1,
    "density_logit": 0,
    "metric_depth": 1,
    "gaussian_means": 1,
    "gaussian_cov": 2,
    "opacity": 0,
    "harmonics": 0,
}


def sample_tensor(x: torch.Tensor, max_elements: int = 100_000) -> torch.Tensor:
    y = x.detach().float().reshape(-1).cpu()
    if y.numel() <= max_elements:
        return y
    idx = torch.linspace(0, y.numel() - 1, max_elements, dtype=torch.float64).long()
    return y[idx]


class TraceHooks:
    def __init__(self, encoder, dimensional: bool):
        self.encoder = encoder
        self.dimensional = dimensional
        self.a = 1.0
        self.captured: dict[str, torch.Tensor] = {}
        self.handles = []
        self.disparity_channel = 3 + encoder.cfg.depth_unet_feat_dim
        self.gpp = encoder.cfg.gaussians_per_pixel

    def set_context(self, context: dict) -> None:
        inv_span = float((1.0 / context["near"] - 1.0 / context["far"]).mean())
        self.a = inv_span / REF_INV_SPAN if self.dimensional else 1.0

    def install(self):
        def refine_pre(_module, inputs):
            (x,) = inputs
            d = self.disparity_channel
            self.captured["coarse_disparity"] = sample_tensor(x[:, d : d + 1])
            self.captured["match_confidence"] = sample_tensor(x[:, d + 1 : d + 2])
            if not self.dimensional:
                return None
            y = x.clone()
            y[:, d : d + 1] /= self.a
            return (y,)

        def refine_post(_module, _inputs, output):
            self.captured["refine_feature"] = sample_tensor(output)
            return output

        def disp_post(_module, _inputs, output):
            y = output
            if self.dimensional:
                y = output.clone()
                y[:, : self.gpp] *= self.a
            self.captured["delta_disparity"] = sample_tensor(y[:, : self.gpp])
            self.captured["density_logit"] = sample_tensor(y[:, self.gpp :])
            return y

        self.handles = [
            self.encoder.depth_predictor.refine_unet.register_forward_pre_hook(refine_pre),
            self.encoder.depth_predictor.refine_unet.register_forward_hook(refine_post),
            self.encoder.depth_predictor.to_disparity.register_forward_hook(disp_post),
        ]
        return self

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def capture(encoder, hooks: TraceHooks, context: dict, scene: str, device: torch.device):
    hooks.captured = {}
    hooks.set_context(context)
    dump = {}
    with torch.inference_mode():
        g = encoder(
            H.todev(context, device),
            global_step=300000,
            deterministic=True,
            visualization_dump=dump,
            scene_names=[scene],
        )
    out = dict(hooks.captured)
    out.update({
        "metric_depth": sample_tensor(dump["depth"]),
        "gaussian_means": sample_tensor(g.means),
        "gaussian_cov": sample_tensor(g.covariances),
        "opacity": sample_tensor(g.opacities),
        "harmonics": sample_tensor(g.harmonics),
    })
    return out, float(hooks.a)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2, choices=[2, 4, 6])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mode", choices=["raw", "dimensional"], default="raw")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.3, 0.8, 1.25, 3.0])
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device)
    scene, context = H.load_context(args.scene_index, args.views)
    encoder = H.make_encoder(device, args.views)
    hooks = TraceHooks(encoder, args.mode == "dimensional").install()
    try:
        ref, a0 = capture(encoder, hooks, context, scene, device)
        observations = {k: [] for k in ref}
        ratios = {}
        for s in args.scales:
            got, a = capture(encoder, hooks, H.transform(context, s), scene, device)
            ratios[float(s)] = a
            for key in ref:
                observations[key].append((float(s), got[key]))

        rows = []
        for key, expected in EXPECTED.items():
            fit = fit_length_exponent(ref[key], observations[key])
            row = {
                "node": key,
                "semantic_exponent": expected,
                "best_fit_exponent": fit.exponent,
                "best_fit_gap": fit.aggregate_gap,
                "semantic_gap": expected_exponent_gap(ref[key], observations[key], expected),
                "runner_up_exponent": fit.runner_up_exponent,
                "runner_up_gap": fit.runner_up_gap,
                "fit_margin": fit.margin,
                "per_scale_best_gap": fit.per_scale_gap,
            }
            rows.append(row)
            print(json.dumps({"event": "node", **row}, sort_keys=True), flush=True)
        summary = {
            "event": "summary", "model": "MVSplat", "mode": args.mode,
            "scene": scene, "views": args.views, "scales": args.scales,
            "unit_ratio_reference": a0, "unit_ratios": ratios, "nodes": rows,
        }
        out = ROOT / "results" / f"unittrace_mvsplat_{args.mode}_scene{args.scene_index}_{args.views}v.json"
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"RESULT_JSON={out}", flush=True)
    finally:
        hooks.close()


if __name__ == "__main__":
    main()

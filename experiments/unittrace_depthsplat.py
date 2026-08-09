#!/usr/bin/env python3
"""Automatic runtime length-exponent trace through DepthSplat.

This complements the hand-written causal ablations: it asks, at each selected
interface, whether *any* simple L^k transformation law explains the activation
under several passive world-unit changes, and compares that numerical fit with
the interface's semantic contract.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from run_depthsplat_gcg import load_context, make_encoder, todev, transform  # noqa: E402
from src.unit_trace import expected_exponent_gap, fit_length_exponent  # noqa: E402
import depthsplat_dimensional_render_all as D  # noqa: E402

REF_INV_SPAN = 1.0 / 0.5 - 1.0 / 200.0
EXPECTED = {
    "match0": 0,
    "match1": 0,
    "low_inv": -1,
    "residual_inv": -1,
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
    # Deterministic, evenly spread subsample; no data-dependent selection.
    idx = torch.linspace(0, y.numel() - 1, max_elements, dtype=torch.float64).long()
    return y[idx]


def set_state(state: D.GaugeState, context: dict, enabled: bool) -> None:
    if not enabled:
        state.a = 1.0
        return
    inv_span = float((context["near"].reciprocal() - context["far"].reciprocal()).mean())
    state.a = inv_span / REF_INV_SPAN


def capture(encoder, context: dict, scene: str, device: torch.device, state, dimensional: bool):
    captured: dict[str, torch.Tensor] = {}

    def upsampler_hook(module, args, kwargs, output):
        captured["low_inv"] = sample_tensor(kwargs["depth"])
        captured["residual_inv"] = sample_tensor(output)

    def predictor_hook(module, args, kwargs, output):
        captured["match0"] = sample_tensor(output["match_probs"][0])
        captured["match1"] = sample_tensor(output["match_probs"][1])

    h1 = encoder.depth_predictor.upsampler.register_forward_hook(upsampler_hook, with_kwargs=True)
    h2 = encoder.depth_predictor.register_forward_hook(predictor_hook, with_kwargs=True)
    try:
        set_state(state, context, dimensional)
        with torch.inference_mode():
            out = encoder(todev(context, device), global_step=0, deterministic=True, scene_names=[scene])
    finally:
        h1.remove(); h2.remove()

    g = out["gaussians"]
    captured.update({
        "metric_depth": sample_tensor(out["depths"]),
        "gaussian_means": sample_tensor(g.means),
        "gaussian_cov": sample_tensor(g.covariances),
        "opacity": sample_tensor(g.opacities),
        "harmonics": sample_tensor(g.harmonics),
    })
    return captured, float(state.a)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2, choices=[2, 4, 6])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mode", choices=["raw", "dimensional"], default="raw")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.3, 0.8, 1.25, 3.0])
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    scene, context = load_context(args.scene_index, args.views)
    encoder = make_encoder(device)
    state = D.GaugeState()
    cleanup = D.install_dimensional_adapter(encoder, state) if args.mode == "dimensional" else None
    try:
        ref, a0 = capture(encoder, context, scene, device, state, args.mode == "dimensional")
        observations = {k: [] for k in ref}
        ratios = {}
        for s in args.scales:
            got, a = capture(encoder, transform(context, s), scene, device, state, args.mode == "dimensional")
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
            "event": "summary",
            "model": "DepthSplat",
            "mode": args.mode,
            "scene": scene,
            "views": args.views,
            "scales": args.scales,
            "unit_ratio_reference": a0,
            "unit_ratios": ratios,
            "nodes": rows,
        }
        out = ROOT / "results" / f"unittrace_depthsplat_{args.mode}_scene{args.scene_index}_{args.views}v.json"
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"RESULT_JSON={out}", flush=True)
    finally:
        if cleanup is not None:
            cleanup()


if __name__ == "__main__":
    main()

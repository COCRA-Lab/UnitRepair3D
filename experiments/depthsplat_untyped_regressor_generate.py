#!/usr/bin/env python3
"""Process-isolated DepthSplat input-channel candidate generator.

The generator receives only a declared runtime module boundary and a passive
length-unit orbit. It imports no UnitRepair contract/spec/semantic evaluator.
For the boundary's first tensor input it measures each channel's deviation from
L^0, selects the strongest anomaly, and emits that channel plus its immediate
siblings. This generates locations only; it does not assign semantic L^k type.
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

import untyped_interface_scan as U  # noqa: E402
from src.unit_trace import expected_exponent_gap, fit_length_exponent  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--module-path", required=True)
    ap.add_argument("--scales", type=float, nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--samples-per-channel", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    H, scene, context, model, infer = U.load_backend(
        "depthsplat", device, args.chunk, args.scene
    )
    scanner = U.RuntimeInputScanner(
        model, max_channels=512, samples_per_channel=args.samples_per_channel
    ).install()
    captures = []
    try:
        scanner.clear()
        infer(context)
        if args.module_path not in scanner.current:
            raise RuntimeError(f"declared boundary {args.module_path!r} not captured")
        reference = scanner.current[args.module_path]
        for scale in args.scales:
            scanner.clear()
            infer(H.transform(context, float(scale)))
            if args.module_path not in scanner.current:
                raise RuntimeError(f"boundary missing at scale {scale}")
            captures.append((float(scale), scanner.current[args.module_path]))
    finally:
        scanner.close()

    rows = []
    for channel, ref in enumerate(reference["channels"]):
        observations = [(s, cap["channels"][channel]) for s, cap in captures]
        fit = fit_length_exponent(ref, observations)
        rows.append(
            {
                "channel": channel,
                "best_fit_exponent": fit.exponent,
                "best_fit_gap": fit.aggregate_gap,
                "fit_margin": fit.margin,
                "l0_gap": expected_exponent_gap(ref, observations, 0),
            }
        )
    ranked = sorted(rows, key=lambda r: (-float(r["l0_gap"]), int(r["channel"])))
    center = int(ranked[0]["channel"])
    n_channels = len(rows)
    candidates = sorted({c for c in (center - 1, center, center + 1) if 0 <= c < n_channels})
    runner_up = float(ranked[1]["l0_gap"]) if len(ranked) > 1 else 0.0
    payload = {
        "metadata": {
            "model": "DepthSplat released DL3DV checkpoint",
            "chunk": args.chunk,
            "scene": scene,
            "module_path": args.module_path,
            "input_port": reference["port"],
            "shape": reference["shape"],
            "scales": [float(x) for x in args.scales],
            "imports_unitrepair_contracts": False,
            "reads_semantic_spec": False,
            "reads_expected_channel": False,
            "reads_expected_exponent": False,
            "selection_role": "location candidate generation only",
        },
        "channel_orbits": rows,
        "anomaly": {
            "center_channel": center,
            "center_l0_gap": float(ranked[0]["l0_gap"]),
            "runner_up_l0_gap": runner_up,
            "gap_ratio": float(ranked[0]["l0_gap"]) / max(runner_up, 1e-12),
        },
        "generated_candidate_channels": candidates,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "out": str(out),
                "center": center,
                "center_raw_k": rows[center]["best_fit_exponent"],
                "candidates": candidates,
                "gap_ratio": payload["anomaly"]["gap_ratio"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

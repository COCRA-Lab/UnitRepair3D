#!/usr/bin/env python3
"""Development scanner for answer-free learned-boundary discovery.

Unlike ``untyped_interface_scan.py``, this scanner does not require an anomalous
channel to fit a reliable nonzero integer L^k exponent.  It ranks a runtime
module by sparse disagreement in the histogram of per-channel empirical
exponents.  L^0 residual magnitude is used only after module proposal to choose
a local channel neighborhood, never to score the module itself.

This is candidate generation only.  It imports no UnitRepair semantic contract
or expected module/channel/type and must not be treated as semantic typing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import untyped_interface_scan as U  # noqa: E402
from replay_boundary_histogram_ranking import sparse_disagreement_score  # noqa: E402
from src.unit_trace import expected_exponent_gap, fit_length_exponent  # noqa: E402


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(x) for x in values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    w = pos - lo
    return xs[lo] * (1.0 - w) + xs[hi] * w


def score_module(channel_rows: list[dict]) -> dict:
    ranked = sorted(channel_rows, key=lambda r: (-float(r["l0_gap"]), int(r["channel"])))
    center = ranked[0]
    rest = [float(r["l0_gap"]) for r in ranked[1:]]
    rest_q95 = quantile(rest, 0.95)
    rest_median = quantile(rest, 0.50)
    flat_fraction = sum(g < 0.05 for g in rest) / max(1, len(rest))
    contrast = float(center["l0_gap"]) / max(rest_q95, 1e-6)
    counts = {
        str(k): sum(int(r["best_fit_exponent"]) == k for r in channel_rows)
        for k in sorted({int(r["best_fit_exponent"]) for r in channel_rows})
    }
    hist_score, hist_diag = sparse_disagreement_score({"best_fit_exponent_counts": counts})
    return {
        "center_channel": int(center["channel"]),
        "center_l0_gap": float(center["l0_gap"]),
        "center_raw_best_fit_exponent": int(center["best_fit_exponent"]),
        "center_raw_best_fit_gap": float(center["best_fit_gap"]),
        "runner_up_l0_gap": float(ranked[1]["l0_gap"]) if len(ranked) > 1 else 0.0,
        "rest_q95_l0_gap": rest_q95,
        "rest_median_l0_gap": rest_median,
        "flat_sibling_fraction": flat_fraction,
        "contrast_to_rest_q95": contrast,
        "best_fit_exponent_counts": counts,
        "histogram_diagnostics": hist_diag,
        "boundary_anomaly_score": hist_score,
        "module_score_uses_l0_residual": False,
    }


def signature(row: dict) -> tuple:
    # Match the development replay: identical input shape + exponent histogram
    # count as one source-name-agnostic boundary candidate.
    return (
        tuple(row["shape"]),
        tuple(sorted((int(k), int(v)) for k, v in row["anomaly"]["best_fit_exponent_counts"].items())),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat"], required=True)
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--samples-per-channel", type=int, default=512)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    H, scene, context, model, infer = U.load_backend(args.model, device, args.chunk, args.scene)
    scanner = U.RuntimeInputScanner(model, max_channels=512, samples_per_channel=args.samples_per_channel).install()
    captures = []
    try:
        scanner.clear(); infer(context)
        reference = scanner.current; ref_order = list(scanner.order)
        for scale in args.scales:
            scanner.clear(); infer(H.transform(context, float(scale)))
            captures.append((float(scale), scanner.current))
    finally:
        scanner.close()

    rows = []
    for execution_index, path in enumerate(ref_order):
        r = reference[path]
        if any(path not in cap or cap[path]["shape"] != r["shape"] for _, cap in captures):
            continue
        channel_rows = []
        for channel, ref in enumerate(r["channels"]):
            obs = [(s, cap[path]["channels"][channel]) for s, cap in captures]
            fit = fit_length_exponent(ref, obs)
            channel_rows.append({
                "channel": channel,
                "best_fit_exponent": int(fit.exponent),
                "best_fit_gap": float(fit.aggregate_gap),
                "fit_margin": float(fit.margin),
                "l0_gap": float(expected_exponent_gap(ref, obs, 0)),
            })
        anomaly = score_module(channel_rows)
        rows.append({
            "execution_index": execution_index,
            "module_path": path,
            "input_port": r["port"],
            "shape": r["shape"],
            "channels": len(channel_rows),
            "channel_orbits": channel_rows,
            "anomaly": anomaly,
        })

    raw_ranked = sorted(rows, key=lambda r: (-r["anomaly"]["boundary_anomaly_score"], r["execution_index"]))
    dedup = []
    seen = set()
    for row in raw_ranked:
        sig = signature(row)
        if sig in seen:
            continue
        seen.add(sig); dedup.append(row)

    payload = {
        "metadata": {
            "role": "development candidate generation only",
            "model": args.model,
            "chunk": args.chunk,
            "scene": scene,
            "scales": [float(x) for x in args.scales],
            "imports_unitrepair_contracts": False,
            "reads_semantic_spec": False,
            "reads_expected_module": False,
            "reads_expected_channel": False,
            "reads_expected_exponent": False,
            "score_uses_exponent_histogram_only": True,
            "score_requires_reliable_exponent": False,
            "module_score_uses_l0_residual": False,
            "captured_modules": len(rows),
            "claim_boundary": "ranks runtime learned-interface candidates; does not assign semantic type or certify repair",
        },
        "ranked_candidates": dedup[: args.top],
        "raw_ranked_count": len(raw_ranked),
        "deduplicated_count": len(dedup),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "result": str(out),
        "top": [
            {
                "rank": i + 1,
                "module_path": r["module_path"],
                "score": r["anomaly"]["boundary_anomaly_score"],
                "center": r["anomaly"]["center_channel"],
                "center_l0_gap": r["anomaly"]["center_l0_gap"],
                "raw_k": r["anomaly"]["center_raw_best_fit_exponent"],
                "raw_fit_gap": r["anomaly"]["center_raw_best_fit_gap"],
                "contrast": r["anomaly"]["contrast_to_rest_q95"],
                "flat": r["anomaly"]["flat_sibling_fraction"],
            }
            for i, r in enumerate(dedup[: args.top])
        ],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

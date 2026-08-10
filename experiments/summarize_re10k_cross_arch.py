#!/usr/bin/env python3
"""Summarize matched four-scale RE10K Unit-GCG evidence across two models."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def load(p: Path):
    return json.loads(p.read_text())


def depth_rows(mode: str):
    rows = []
    for scene in (0, 1):
        p = ROOT / "outputs" / "render_gcg" / f"depthsplat_re10k_{mode}_scene{scene}_2v.json"
        d = load(p)
        for s, m in d["scales"].items():
            rows.append({
                "scene": d["metadata"]["scene"],
                "scale": float(s),
                "rgb_mae": float(m["mae_to_reference_mean"]),
                "depth_error": float(m["depth_relative_mae"]),
                "cov_error": float(m["cov_relative_mae"]),
                "source": str(p.relative_to(ROOT)),
            })
    return rows


def mv_rows(mode: str):
    rows = []
    for scene in (0, 1):
        p = ROOT / "results" / "mvsplat_re10k" / f"mvsplat_re10k_{mode}_scene{scene}.json"
        d = load(p)
        for s, m in d["scales"].items():
            rows.append({
                "scene": d["metadata"]["scene"],
                "scale": float(s),
                "rgb_mae": float(m["rgb_mae_mean"]),
                "depth_error": float(m["depth_rel_l2_after_undo"]),
                "cov_error": float(m["cov_rel_l2_after_undo"]),
                "source": str(p.relative_to(ROOT)),
            })
    return rows


def summarize(raw, compiled):
    raw_map = {(x["scene"], x["scale"]): x for x in raw}
    comp_map = {(x["scene"], x["scale"]): x for x in compiled}
    if set(raw_map) != set(comp_map):
        raise RuntimeError("raw/compiled RE10K case mismatch")
    if sorted({x["scale"] for x in raw}) != [0.1, 0.5, 2.0, 10.0]:
        raise RuntimeError("unexpected RE10K scale protocol")
    raw_mae = [raw_map[k]["rgb_mae"] for k in sorted(raw_map)]
    comp_mae = [comp_map[k]["rgb_mae"] for k in sorted(comp_map)]
    raw_depth = [raw_map[k]["depth_error"] for k in sorted(raw_map)]
    comp_depth = [comp_map[k]["depth_error"] for k in sorted(comp_map)]
    return {
        "cases": len(raw_map),
        "raw_rgb_failures_mae_gt_0.01": sum(x > 0.01 for x in raw_mae),
        "compiled_rgb_successes_mae_lt_0.001": sum(x < 0.001 for x in comp_mae),
        "raw_rgb_mae": {"min": min(raw_mae), "median": median(raw_mae), "max": max(raw_mae)},
        "compiled_rgb_mae": {"min": min(comp_mae), "median": median(comp_mae), "max": max(comp_mae)},
        "raw_depth_error": {"median": median(raw_depth), "max": max(raw_depth)},
        "compiled_depth_error": {"median": median(comp_depth), "max": max(comp_depth)},
    }


def main():
    ds_raw = depth_rows("raw")
    ds_comp = depth_rows("compiled")
    mv_raw = mv_rows("raw")
    mv_comp = mv_rows("compiled")
    ds = summarize(ds_raw, ds_comp)
    mv = summarize(mv_raw, mv_comp)

    # The old hand-written dimensional adapter remains as an independent
    # implementation cross-check for DepthSplat. Compare its observable MAE to
    # compiler output; do not require bitwise equality across separate GPU runs.
    ds_dim = depth_rows("dimensional")
    dim_map = {(x["scene"], x["scale"]): x for x in ds_dim}
    comp_map = {(x["scene"], x["scale"]): x for x in ds_comp}
    ds_compiler_manual_mae_diff_max = max(
        abs(comp_map[k]["rgb_mae"] - dim_map[k]["rgb_mae"]) for k in comp_map
    )

    aggregate_cases = ds["cases"] + mv["cases"]
    aggregate_raw = ds["raw_rgb_failures_mae_gt_0.01"] + mv["raw_rgb_failures_mae_gt_0.01"]
    aggregate_comp = ds["compiled_rgb_successes_mae_lt_0.001"] + mv["compiled_rgb_successes_mae_lt_0.001"]
    payload = {
        "protocol": {
            "dataset": "RE10K local two-scene 720p test subset",
            "scenes": 2,
            "scales": [0.1, 0.5, 2.0, 10.0],
            "rgb_raw_failure_threshold_mae": 0.01,
            "rgb_compiled_success_threshold_mae": 0.001,
            "important_provenance": {
                "DepthSplat": "released RE10K checkpoint; in-domain checkpoint/dataset pairing",
                "MVSplat": "released DL3DV checkpoint evaluated on RE10K as an OOD metamorphic test; not a standard RE10K quality claim",
            },
        },
        "DepthSplat": ds,
        "MVSplat": mv,
        "DepthSplat_compiler_vs_legacy_dimensional": {
            "max_abs_rgb_mae_difference_across_separate_runs": ds_compiler_manual_mae_diff_max,
        },
        "aggregate": {
            "cases": aggregate_cases,
            "raw_rgb_failures": aggregate_raw,
            "compiled_rgb_successes": aggregate_comp,
            "all_raw_fail": aggregate_raw == aggregate_cases,
            "all_compiled_pass": aggregate_comp == aggregate_cases,
        },
    }
    if not payload["aggregate"]["all_raw_fail"] or not payload["aggregate"]["all_compiled_pass"]:
        raise AssertionError(payload["aggregate"])
    out = ROOT / "results" / "re10k_cross_arch_unit_summary.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate an automatic first dimensional-leak report from UnitTrace outputs.

A node is flagged when either (a) its best empirical length exponent differs
from the declared semantic exponent, or (b) its semantic equivariance gap is
above a fixed tolerance. The *first* flagged node in execution order is the
reported first leak. No model-specific node name is used by the detector.
"""
from __future__ import annotations

import glob
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "unittrace_first_leak_report.json"
SEMANTIC_GAP_THRESHOLD = 0.05


def first_leak(trace: dict):
    for index, node in enumerate(trace["nodes"]):
        exponent_mismatch = node["best_fit_exponent"] != node["semantic_exponent"]
        high_semantic_gap = node["semantic_gap"] > SEMANTIC_GAP_THRESHOLD
        if exponent_mismatch or high_semantic_gap:
            return {
                "index": index,
                "node": node["node"],
                "semantic_exponent": node["semantic_exponent"],
                "best_fit_exponent": node["best_fit_exponent"],
                "semantic_gap": node["semantic_gap"],
                "exponent_mismatch": exponent_mismatch,
                "high_semantic_gap": high_semantic_gap,
            }
    return None


def load_traces():
    paths = sorted(glob.glob(str(RESULTS / "unittrace_*_scene*_?v.json")))
    traces = []
    for path in paths:
        trace = json.loads(Path(path).read_text())
        traces.append({
            "path": str(Path(path).relative_to(ROOT)),
            "model": trace["model"],
            "mode": trace["mode"],
            "scene": trace["scene"],
            "views": trace["views"],
            "first_leak": first_leak(trace),
        })
    return traces


def summarize(traces):
    groups = defaultdict(list)
    for trace in traces:
        groups[(trace["model"], trace["mode"])].append(trace)
    out = {}
    for (model, mode), rows in sorted(groups.items()):
        names = [row["first_leak"]["node"] if row["first_leak"] else None for row in rows]
        nonnull = [x for x in names if x is not None]
        gaps = [row["first_leak"]["semantic_gap"] for row in rows if row["first_leak"]]
        out[f"{model}:{mode}"] = {
            "runs": len(rows),
            "first_leak_counts": {str(k): v for k, v in Counter(names).items()},
            "all_runs_same_first_leak": len(set(names)) == 1,
            "first_leak": names[0] if len(set(names)) == 1 else None,
            "runs_with_no_flagged_leak": sum(x is None for x in names),
            "first_leak_semantic_gap_median": statistics.median(gaps) if gaps else None,
            "first_leak_semantic_gap_min": min(gaps) if gaps else None,
            "first_leak_semantic_gap_max": max(gaps) if gaps else None,
        }
    return out


def causal_crosscheck(summary):
    depth = json.loads((RESULTS / "depthsplat_upsampler_only_21scene_summary.json").read_text())
    mvs = json.loads((RESULTS / "mvsplat_mechanism_21scene_summary.json").read_text())
    return {
        "DepthSplat": {
            "automatic_first_leak": summary["DepthSplat:raw"]["first_leak"],
            "independent_causal_intervention": "learned inverse-depth residual upsampler",
            "causal_depth_success": depth["confirmatory_checks"]["depth_success"],
            "causal_covariance_remains_failed": depth["confirmatory_checks"]["covariance_remains_failed"],
            "casewise_depth_matches_full": depth["confirmatory_checks"]["upsampler_depth_exactly_matches_full_metric_casewise"],
        },
        "MVSplat": {
            "automatic_first_leak": summary["MVSplat:raw"]["first_leak"],
            "independent_causal_intervention": "learned full-resolution disparity refiner",
            "refiner_depth_success": mvs["confirmatory_checks"]["refiner_depth_success"],
            "refiner_rgb_success": mvs["confirmatory_checks"]["refiner_rgb_success"],
            "warp_depth_remains_failed": mvs["confirmatory_checks"]["warp_depth_remains_failed"],
            "warp_rgb_remains_failed": mvs["confirmatory_checks"]["warp_rgb_remains_failed"],
            "refiner_over_full_depth_ratio_median": mvs["contrasts"]["median_refiner_over_full_depth_ratio"],
            "warp_over_raw_depth_ratio_median": mvs["contrasts"]["median_warp_over_raw_depth_ratio"],
        },
    }


def static_constant_summary():
    data = json.loads((RESULTS / "numeric_clamp_candidates.json").read_text())
    rows = data["candidates"]
    projective = [
        r for r in rows
        if r.get("bound_kind") == "clamp_min_depth" and abs(float(r.get("literal_value", 0.0)) - 1e-3) < 1e-12
    ]
    return {
        "all_numeric_candidates": data["candidate_count"],
        "projective_length_epsilon_candidates": projective,
        "interpretation": "Static candidates are proposals only; runtime UnitTrace and causal ablation determine whether they are active failures in a given unit regime.",
    }


def main():
    traces = load_traces()
    if len(traces) != 24:
        raise RuntimeError(f"expected 24 UnitTrace files, found {len(traces)}")
    summary = summarize(traces)
    result = {
        "detector": {
            "semantic_gap_threshold": SEMANTIC_GAP_THRESHOLD,
            "rule": "first node with best_fit_exponent != semantic_exponent OR semantic_gap > threshold",
            "model_specific_node_names_used_by_detector": False,
        },
        "summary": summary,
        "causal_crosscheck": causal_crosscheck(summary),
        "static_constant_summary": static_constant_summary(),
        "traces": traces,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "traces"}, indent=2))
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

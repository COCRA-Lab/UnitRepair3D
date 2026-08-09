#!/usr/bin/env python3
"""Summarize the locked 21-scene upsampler-only mechanism confirmation.

The protocol was fixed before these prevalence results were generated. This
script reports all 42 cases and directly contrasts the intervention against the
pre-existing raw and full dimensional-repair prevalence results.
"""
from __future__ import annotations

import glob
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "dl3dv_upsampler_only_confirmation_protocol.json"
INPUT_GLOB = ROOT / "results" / "upsampler_only_prevalence" / "depthsplat_upsampler_only_*.json"
REFERENCE = ROOT / "results" / "depthsplat_prevalence_21scene_summary.json"
OUTPUT = ROOT / "results" / "depthsplat_upsampler_only_21scene_summary.json"


def desc(values: list[float]) -> dict[str, float]:
    xs = sorted(float(x) for x in values)
    n = len(xs)

    def quantile(p: float) -> float:
        pos = (n - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        t = pos - lo
        return xs[lo] * (1.0 - t) + xs[hi] * t

    return {
        "min": xs[0],
        "q25": quantile(0.25),
        "median": statistics.median(xs),
        "q75": quantile(0.75),
        "max": xs[-1],
        "mean": statistics.fmean(xs),
    }


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text())
    files = sorted(Path(p) for p in glob.glob(str(INPUT_GLOB)))
    cases: list[dict] = []
    protocol_hashes = set()
    for path in files:
        data = json.loads(path.read_text())
        protocol_hashes.add(data["metadata"]["protocol_sha256"])
        for row in data["rows"]:
            for scale, metrics in row["scales"].items():
                cases.append({
                    "scene": row["scene"],
                    "chunk": row["chunk"],
                    "scale": float(scale),
                    **metrics,
                })

    reference = json.loads(REFERENCE.read_text())
    ref = {(x["scene"], float(x["scale"])): x for x in reference["cases"]}

    expected_scenes = int(protocol["num_scenes"])
    expected_cases = expected_scenes * len(protocol["unit_scales"])
    if len(files) != 7 or len(cases) != expected_cases or len(ref) != expected_cases:
        raise RuntimeError(
            f"incomplete inputs: files={len(files)}, cases={len(cases)}, refs={len(ref)}"
        )
    if len(protocol_hashes) != 1:
        raise RuntimeError(f"mixed protocol hashes: {sorted(protocol_hashes)}")

    depth = [x["depth_rel_l2_after_undo"] for x in cases]
    means = [x["means_rel_l2_after_undo"] for x in cases]
    cov = [x["cov_rel_l2_after_undo"] for x in cases]
    raw_depth = [ref[(x["scene"], x["scale"])]["raw_depth_rel_l2"] for x in cases]
    full_depth = [ref[(x["scene"], x["scale"])]["dim_depth_rel_l2"] for x in cases]
    raw_cov = [ref[(x["scene"], x["scale"])]["raw_cov_rel_l2"] for x in cases]
    full_cov = [ref[(x["scene"], x["scale"])]["dim_cov_rel_l2"] for x in cases]

    depth_threshold = float(protocol["thresholds"]["depth_rel_l2_success"])
    cov_threshold = float(protocol["thresholds"]["covariance_remains_failed"])
    scenes = sorted({x["scene"] for x in cases})

    depth_casewise_diff = [
        abs(x["depth_rel_l2_after_undo"] - ref[(x["scene"], x["scale"])]["dim_depth_rel_l2"])
        for x in cases
    ]

    result = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": next(iter(protocol_hashes)),
            "reference": str(REFERENCE.relative_to(ROOT)),
            "num_files": len(files),
            "num_scenes": len(scenes),
            "num_cases": len(cases),
            "scales": sorted({x["scale"] for x in cases}),
        },
        "confirmatory_checks": {
            "depth_success": {
                "threshold_lt": depth_threshold,
                "success": sum(x < depth_threshold for x in depth),
                "total": len(depth),
            },
            "covariance_remains_failed": {
                "threshold_gt": cov_threshold,
                "success": sum(x > cov_threshold for x in cov),
                "total": len(cov),
            },
            "scene_depth_success_both_scales": {
                "success": sum(
                    all(
                        x["depth_rel_l2_after_undo"] < depth_threshold
                        for x in cases if x["scene"] == scene
                    )
                    for scene in scenes
                ),
                "total": len(scenes),
            },
            "scene_covariance_failed_both_scales": {
                "success": sum(
                    all(
                        x["cov_rel_l2_after_undo"] > cov_threshold
                        for x in cases if x["scene"] == scene
                    )
                    for scene in scenes
                ),
                "total": len(scenes),
            },
            "upsampler_depth_exactly_matches_full_metric_casewise": all(
                x == 0.0 for x in depth_casewise_diff
            ),
            "max_abs_depth_metric_difference_upsampler_vs_full": max(depth_casewise_diff),
        },
        "metrics": {
            "upsampler_depth_rel_l2": desc(depth),
            "upsampler_means_rel_l2": desc(means),
            "upsampler_cov_rel_l2": desc(cov),
            "raw_depth_rel_l2": desc(raw_depth),
            "full_depth_rel_l2": desc(full_depth),
            "raw_cov_rel_l2": desc(raw_cov),
            "full_cov_rel_l2": desc(full_cov),
        },
        "contrasts": {
            "median_raw_to_upsampler_depth_reduction": statistics.median(raw_depth) / statistics.median(depth),
            "median_upsampler_to_full_depth_ratio": statistics.median(depth) / max(statistics.median(full_depth), 1e-30),
            "median_upsampler_cov_to_full_cov_ratio": statistics.median(cov) / max(statistics.median(full_cov), 1e-30),
            "median_upsampler_cov_vs_raw_cov_ratio": statistics.median(cov) / statistics.median(raw_cov),
        },
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))
    print(f"RESULT_JSON={OUTPUT}")


if __name__ == "__main__":
    main()

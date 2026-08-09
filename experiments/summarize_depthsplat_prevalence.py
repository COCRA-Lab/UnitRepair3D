#!/usr/bin/env python3
"""Aggregate preregistered 21-scene DepthSplat Unit-GCG prevalence results."""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "experiments" / "dl3dv_prevalence_manifest.json").read_text())
RESULT_DIR = ROOT / "results" / "prevalence"
SCALES = (0.5, 2.0)

# Defined before examining prevalence outcomes.
RAW_FAILURE_DEPTH_REL_L2 = 0.05
REPAIRED_SUCCESS_DEPTH_REL_L2 = 0.01
REPAIRED_SUCCESS_MEANS_REL_L2 = 0.01
REPAIRED_SUCCESS_COV_REL_L2 = 0.03


def gmean(xs):
    xs = [max(float(x), 1e-12) for x in xs]
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054):
    """Two-sided Wilson score interval for a Bernoulli proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    z2 = z * z
    den = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / den
    half = z * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def load_mode(mode: str):
    rows = []
    for item in MANIFEST["chunks"]:
        stem = item["file"].removesuffix(".torch")
        p = RESULT_DIR / f"depthsplat_{mode}_{stem}.json"
        if not p.exists():
            raise FileNotFoundError(p)
        payload = json.loads(p.read_text())
        rows.extend(payload["rows"])
    return {r["scene"]: r for r in rows}


def main():
    raw = load_mode("raw")
    dim = load_mode("dimensional")
    if set(raw) != set(dim):
        raise ValueError("raw/dimensional scene sets differ")
    if len(raw) != MANIFEST["expected_scenes"]:
        raise ValueError(f"expected {MANIFEST['expected_scenes']} scenes, got {len(raw)}")

    cases = []
    scene_rows = []
    for scene in sorted(raw):
        per_scene = {"scene": scene, "chunk": raw[scene]["chunk"], "camera_rms": raw[scene]["camera_rms"]}
        raw_depths=[]; dim_depths=[]; dim_means=[]; dim_covs=[]
        for s in SCALES:
            key=str(float(s))
            r=raw[scene]["scales"][key]
            d=dim[scene]["scales"][key]
            row={
                "scene": scene,
                "chunk": raw[scene]["chunk"],
                "scale": s,
                "raw_depth_rel_l2": r["depth_rel_l2_after_undo"],
                "raw_means_rel_l2": r["means_rel_l2_after_undo"],
                "raw_cov_rel_l2": r["cov_rel_l2_after_undo"],
                "dim_depth_rel_l2": d["depth_rel_l2_after_undo"],
                "dim_means_rel_l2": d["means_rel_l2_after_undo"],
                "dim_cov_rel_l2": d["cov_rel_l2_after_undo"],
            }
            row["raw_failure"] = row["raw_depth_rel_l2"] > RAW_FAILURE_DEPTH_REL_L2
            row["repair_success"] = (
                row["dim_depth_rel_l2"] < REPAIRED_SUCCESS_DEPTH_REL_L2
                and row["dim_means_rel_l2"] < REPAIRED_SUCCESS_MEANS_REL_L2
                and row["dim_cov_rel_l2"] < REPAIRED_SUCCESS_COV_REL_L2
            )
            cases.append(row)
            raw_depths.append(row["raw_depth_rel_l2"])
            dim_depths.append(row["dim_depth_rel_l2"])
            dim_means.append(row["dim_means_rel_l2"])
            dim_covs.append(row["dim_cov_rel_l2"])
        per_scene.update({
            "raw_depth_gmean": gmean(raw_depths),
            "dim_depth_gmean": gmean(dim_depths),
            "dim_means_gmean": gmean(dim_means),
            "dim_cov_gmean": gmean(dim_covs),
            "raw_failure_both_scales": all(x > RAW_FAILURE_DEPTH_REL_L2 for x in raw_depths),
            "repair_success_both_scales": all(x < REPAIRED_SUCCESS_DEPTH_REL_L2 for x in dim_depths)
                and all(x < REPAIRED_SUCCESS_MEANS_REL_L2 for x in dim_means)
                and all(x < REPAIRED_SUCCESS_COV_REL_L2 for x in dim_covs),
        })
        scene_rows.append(per_scene)

    raw_case_successes = sum(r["raw_failure"] for r in cases)
    repair_case_successes = sum(r["repair_success"] for r in cases)
    raw_scene_successes = sum(r["raw_failure_both_scales"] for r in scene_rows)
    repair_scene_successes = sum(r["repair_success_both_scales"] for r in scene_rows)
    raw_depth_values = [r["raw_depth_rel_l2"] for r in cases]
    dim_depth_values = [r["dim_depth_rel_l2"] for r in cases]
    dim_means_values = [r["dim_means_rel_l2"] for r in cases]
    dim_cov_values = [r["dim_cov_rel_l2"] for r in cases]

    summary = {
        "preregistered_thresholds": {
            "raw_failure_depth_rel_l2_gt": RAW_FAILURE_DEPTH_REL_L2,
            "repair_depth_rel_l2_lt": REPAIRED_SUCCESS_DEPTH_REL_L2,
            "repair_means_rel_l2_lt": REPAIRED_SUCCESS_MEANS_REL_L2,
            "repair_cov_rel_l2_lt": REPAIRED_SUCCESS_COV_REL_L2,
        },
        "scenes": len(scene_rows),
        "cases": len(cases),
        "raw_failure_case_fraction": raw_case_successes / len(cases),
        "raw_failure_case_wilson95": wilson_interval(raw_case_successes, len(cases)),
        "repair_success_case_fraction": repair_case_successes / len(cases),
        "repair_success_case_wilson95": wilson_interval(repair_case_successes, len(cases)),
        "raw_failure_scene_fraction_both_scales": raw_scene_successes / len(scene_rows),
        "raw_failure_scene_wilson95": wilson_interval(raw_scene_successes, len(scene_rows)),
        "repair_success_scene_fraction_both_scales": repair_scene_successes / len(scene_rows),
        "repair_success_scene_wilson95": wilson_interval(repair_scene_successes, len(scene_rows)),
        "raw_depth_rel_l2_median": median(raw_depth_values),
        "raw_depth_rel_l2_min": min(raw_depth_values),
        "raw_depth_rel_l2_max": max(raw_depth_values),
        "dim_depth_rel_l2_median": median(dim_depth_values),
        "dim_depth_rel_l2_max": max(dim_depth_values),
        "dim_means_rel_l2_median": median(dim_means_values),
        "dim_means_rel_l2_max": max(dim_means_values),
        "dim_cov_rel_l2_median": median(dim_cov_values),
        "dim_cov_rel_l2_max": max(dim_cov_values),
        "depth_median_reduction": median(raw_depth_values) / max(median(dim_depth_values), 1e-12),
    }
    out={"summary":summary,"scene_rows":scene_rows,"cases":cases}
    path=ROOT/"results"/"depthsplat_prevalence_21scene_summary.json"
    path.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    print(f"RESULT_JSON={path}")

if __name__ == "__main__":
    main()

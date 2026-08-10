#!/usr/bin/env python3
"""Post-hoc explanation of ACID visual-vs-geometric unit sensitivity.

This analysis never changes or substitutes the preregistered ACID acceptance
criteria.  It asks why some raw posed-model cases have RGB MAE <= 0.01 even
though their typed geometric outputs still violate passive-unit laws.
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "acid_visual_geometric_sensitivity.json"
RGB_SPLIT = 0.01  # the already-preregistered raw-RGB failure threshold


def stats(values: list[float]) -> dict:
    s = sorted(values)
    return {"min": s[0], "median": statistics.median(s), "mean": statistics.fmean(s), "max": s[-1]}


def main() -> None:
    result = {
        "analysis_type": "post-hoc explanatory analysis; never used to retune ACID acceptance",
        "rgb_split_source": "the already-frozen raw RGB MAE > 0.01 criterion in experiments/acid_94scene_unit_prereg.json",
        "rgb_split": RGB_SPLIT,
        "models": {},
    }
    for model in ("depthsplat", "mvsplat"):
        rows = []
        for file in sorted(glob.glob(str(ROOT / "results" / "acid_94scene" / model / "*.json"))):
            rows.extend(json.loads(Path(file).read_text())["rows"])
        if len(rows) != 94:
            raise RuntimeError(f"{model}: expected 94 scenes, got {len(rows)}")
        cases=[]
        for row in rows:
            for scale in ("0.5", "2.0"):
                raw=row["raw"][scale]
                rgb=float(raw["mae_mean"] if model=="depthsplat" else raw["rgb_mae_mean"])
                cases.append({
                    "scene": row["scene"], "scale": float(scale), "rgb_mae": rgb,
                    "depth_rel_l2_after_undo": float(raw["depth_rel_l2_after_undo"]),
                    "means_rel_l2_after_undo": float(raw["means_rel_l2_after_undo"]),
                    "cov_rel_l2_after_undo": float(raw["cov_rel_l2_after_undo"]),
                })
        low=[x for x in cases if x["rgb_mae"] <= RGB_SPLIT]
        high=[x for x in cases if x["rgb_mae"] > RGB_SPLIT]
        def group(xs):
            return {
                "cases": len(xs),
                "rgb_mae": stats([x["rgb_mae"] for x in xs]),
                "depth_rel_l2_after_undo": stats([x["depth_rel_l2_after_undo"] for x in xs]),
                "means_rel_l2_after_undo": stats([x["means_rel_l2_after_undo"] for x in xs]),
                "cov_rel_l2_after_undo": stats([x["cov_rel_l2_after_undo"] for x in xs]),
            }
        corr={}
        for geom in ("depth_rel_l2_after_undo","means_rel_l2_after_undo","cov_rel_l2_after_undo"):
            rho,p=spearmanr([x["rgb_mae"] for x in cases],[x[geom] for x in cases])
            corr[geom]={"spearman_rho":float(rho),"two_sided_p":float(p)}
        result["models"][model]={
            "independent_scenes":94,
            "scene_scale_cases":188,
            "raw_rgb_above_preregistered_threshold":len(high),
            "raw_rgb_at_or_below_preregistered_threshold":len(low),
            "below_rgb_threshold":group(low),
            "above_rgb_threshold":group(high),
            "all_cases":group(cases),
            "rgb_geometry_spearman":corr,
            "interpretation": "Cases below the visual threshold are not treated as preregistered raw RGB failures; their geometric errors are reported only to separate physical type correctness from image-level sensitivity.",
        }
    OUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

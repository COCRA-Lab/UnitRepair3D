#!/usr/bin/env python3
"""Summarize the preregistered 21-scene DL3DV RGB Unit-GCG prevalence study."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "rgb_prevalence"
MANIFEST = ROOT / "experiments" / "dl3dv_prevalence_manifest.json"
PREREG = ROOT / "experiments" / "dl3dv_rgb_prevalence_prereg.json"
OUTPUT = ROOT / "results" / "depthsplat_rgb_prevalence_21scene_summary.json"


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [ctr - half, ctr + half]


def load_mode(mode: str, chunks: list[str]) -> dict[tuple[str, float], dict]:
    cases: dict[tuple[str, float], dict] = {}
    seen_scenes: set[str] = set()
    for chunk in chunks:
        path = RESULT_DIR / f"depthsplat_{mode}_{Path(chunk).stem}.json"
        obj = json.loads(path.read_text())
        assert obj["metadata"]["mode"] == mode
        assert obj["metadata"]["chunk"] == chunk
        for row in obj["rows"]:
            scene = row["scene"]
            if scene in seen_scenes:
                raise AssertionError(f"duplicate scene in {mode}: {scene}")
            seen_scenes.add(scene)
            for scale_s, metrics in row["scales"].items():
                key = (scene, float(scale_s))
                if key in cases:
                    raise AssertionError(f"duplicate case {mode}: {key}")
                cases[key] = {
                    "scene": scene,
                    "chunk": chunk,
                    "scale": float(scale_s),
                    "context_indices": row["context_indices"],
                    "target_indices": row["target_indices"],
                    **metrics,
                }
    if len(seen_scenes) != 21:
        raise AssertionError(f"expected 21 scenes for {mode}, got {len(seen_scenes)}")
    if len(cases) != 42:
        raise AssertionError(f"expected 42 cases for {mode}, got {len(cases)}")
    return cases


def dist(xs: list[float]) -> dict[str, float]:
    return {"min": min(xs), "median": statistics.median(xs), "max": max(xs), "mean": statistics.fmean(xs)}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    prereg = json.loads(PREREG.read_text())
    chunks = [x["file"] for x in manifest["chunks"]]
    if len(chunks) != 7:
        raise AssertionError(f"expected 7 chunks, got {len(chunks)}")

    raw = load_mode("raw", chunks)
    repaired = load_mode("dimensional", chunks)
    if set(raw) != set(repaired):
        raise AssertionError("raw/repaired case sets differ")

    raw_thr = float(prereg["thresholds"]["raw_failure_mae_gt"])
    rep_thr = float(prereg["thresholds"]["repair_success_mae_lt"])
    keys = sorted(raw)
    raw_flags = {k: raw[k]["mae_mean"] > raw_thr for k in keys}
    rep_flags = {k: repaired[k]["mae_mean"] < rep_thr for k in keys}

    scenes = sorted({s for s, _ in keys})
    scales = [float(x) for x in prereg["scales"]]
    scene_raw = {s: all(raw_flags[(s, a)] for a in scales) for s in scenes}
    scene_rep = {s: all(rep_flags[(s, a)] for a in scales) for s in scenes}

    raw_mae = [raw[k]["mae_mean"] for k in keys]
    rep_mae = [repaired[k]["mae_mean"] for k in keys]
    rep_target_mae = [
        t["mae"] for k in keys for t in repaired[k]["per_target"]
    ]
    exact_zero_cases = sum(x == 0.0 for x in rep_mae)
    positive_ratios = [raw[k]["mae_mean"] / repaired[k]["mae_mean"] for k in keys if repaired[k]["mae_mean"] > 0.0]

    weakest_raw_key = min(keys, key=lambda k: raw[k]["mae_mean"])
    worst_rep_key = max(keys, key=lambda k: repaired[k]["mae_mean"])
    worst_target = None
    for k in keys:
        for idx, target_metric in zip(repaired[k]["target_indices"], repaired[k]["per_target"]):
            cand = {
                "scene": k[0], "scale": k[1], "target_index": idx,
                "mae": target_metric["mae"], "psnr": target_metric["psnr"],
                "max_abs": target_metric["max_abs"],
            }
            if worst_target is None or cand["mae"] > worst_target["mae"]:
                worst_target = cand

    paired = []
    for k in keys:
        paired.append({
            "scene": k[0], "scale": k[1],
            "raw_mae": raw[k]["mae_mean"],
            "repaired_mae": repaired[k]["mae_mean"],
            "raw_failure": raw_flags[k], "repair_success": rep_flags[k],
            "target_indices": raw[k]["target_indices"],
        })

    raw_case_k = sum(raw_flags.values())
    rep_case_k = sum(rep_flags.values())
    raw_scene_k = sum(scene_raw.values())
    rep_scene_k = sum(scene_rep.values())
    out = {
        "protocol": {
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "preregistration": str(PREREG.relative_to(ROOT)),
            "chunks": chunks,
            "scenes": len(scenes), "scales": scales, "cases_per_mode": len(keys),
            "targets_per_case": 3,
            "thresholds": prereg["thresholds"],
        },
        "raw": {
            "case_failures": raw_case_k, "case_total": len(keys),
            "case_failure_fraction": raw_case_k / len(keys),
            "case_failure_wilson95": wilson(raw_case_k, len(keys)),
            "scene_failures_both_scales": raw_scene_k, "scene_total": len(scenes),
            "scene_failure_fraction": raw_scene_k / len(scenes),
            "scene_failure_wilson95": wilson(raw_scene_k, len(scenes)),
            "mae": dist(raw_mae),
            "weakest_failure_case": {k: v for k, v in raw[weakest_raw_key].items() if k in ("scene","chunk","scale","mae_mean","psnr_mean")},
        },
        "dimensional_repair": {
            "case_successes": rep_case_k, "case_total": len(keys),
            "case_success_fraction": rep_case_k / len(keys),
            "case_success_wilson95": wilson(rep_case_k, len(keys)),
            "scene_successes_both_scales": rep_scene_k, "scene_total": len(scenes),
            "scene_success_fraction": rep_scene_k / len(scenes),
            "scene_success_wilson95": wilson(rep_scene_k, len(scenes)),
            "mae": dist(rep_mae),
            "exact_zero_case_count": exact_zero_cases,
            "worst_case": {k: v for k, v in repaired[worst_rep_key].items() if k in ("scene","chunk","scale","mae_mean","psnr_mean")},
            "worst_target": worst_target,
        },
        "paired_reduction": {
            "positive_repair_case_count": len(positive_ratios),
            "raw_over_repaired_mae_ratio_positive_only": dist(positive_ratios) if positive_ratios else None,
            "median_raw_mae_over_median_repaired_mae": statistics.median(raw_mae) / statistics.median(rep_mae) if statistics.median(rep_mae) > 0 else None,
        },
        "paired_cases": paired,
    }
    OUTPUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("protocol", "raw", "dimensional_repair", "paired_reduction")}, indent=2))
    print(f"RESULT_JSON={OUTPUT}")


if __name__ == "__main__":
    main()

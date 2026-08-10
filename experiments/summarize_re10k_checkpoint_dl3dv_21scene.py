#!/usr/bin/env python3
"""Aggregate the preregistered RE10K-checkpoint -> fixed-21 DL3DV unit study."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "re10k_checkpoint_dl3dv_21scene_prereg.json"
MANIFEST = ROOT / "experiments" / "dl3dv_prevalence_manifest.json"
BASE = ROOT / "results" / "re10k_checkpoint_dl3dv_21scene"
OUT = ROOT / "results" / "re10k_checkpoint_dl3dv_21scene_summary.json"

MODELS = {
    "DepthSplat-RE10K": ("depthsplat", "depthsplat", "mae_mean"),
    "MVSplat-RE10K": ("mvsplat", "mvsplat", "rgb_mae_mean"),
}


def stat(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def main():
    prereg = json.loads(PREREG.read_text())
    manifest = json.loads(MANIFEST.read_text())
    chunks = [x["file"].removesuffix(".torch") for x in manifest["chunks"]]
    expected_scenes = int(manifest["expected_scenes"])
    n_scales = len(prereg["unit_scales"])
    raw_thr = float(prereg["thresholds"]["raw_rgb_failure_mae_gt"])
    comp_thr = float(prereg["thresholds"]["compiled_rgb_success_mae_lt"])

    summary = {}
    aggregate_cases = aggregate_raw = aggregate_compiled = 0
    evidence = []
    for label, (directory, prefix, metric_key) in MODELS.items():
        mode_rows = {}
        for mode in ("raw", "compiled"):
            files = [BASE / directory / f"{prefix}_{mode}_{chunk}.json" for chunk in chunks]
            missing = [str(p.relative_to(ROOT)) for p in files if not p.exists()]
            if missing:
                raise FileNotFoundError(f"missing {label} {mode} chunks: {missing}")
            evidence.extend(str(p.relative_to(ROOT)) for p in files)
            rows = []
            for path in files:
                payload = json.loads(path.read_text())
                rows.extend(payload["rows"])
            if len(rows) != expected_scenes or len({r["scene"] for r in rows}) != expected_scenes:
                raise RuntimeError(f"{label} {mode}: expected {expected_scenes} unique scenes")
            cases = [(r["scene"], float(scale), metrics) for r in rows for scale, metrics in r["scales"].items()]
            if len(cases) != expected_scenes * n_scales:
                raise RuntimeError(f"{label} {mode}: wrong scene-scale case count")
            mode_rows[mode] = cases

        raw_keys = {(scene, scale) for scene, scale, _ in mode_rows["raw"]}
        compiled_keys = {(scene, scale) for scene, scale, _ in mode_rows["compiled"]}
        if raw_keys != compiled_keys:
            raise RuntimeError(f"{label}: raw/compiled case keys differ")

        raw_values = [float(x[2][metric_key]) for x in mode_rows["raw"]]
        compiled_values = [float(x[2][metric_key]) for x in mode_rows["compiled"]]
        raw_fail = sum(v > raw_thr for v in raw_values)
        compiled_pass = sum(v < comp_thr for v in compiled_values)
        cases = len(raw_values)
        summary[label] = {
            "scenes": expected_scenes,
            "scales": prereg["unit_scales"],
            "cases": cases,
            "raw_rgb_failures": raw_fail,
            "compiled_rgb_successes": compiled_pass,
            "raw_rgb_mae": stat(raw_values),
            "compiled_rgb_mae": stat(compiled_values),
            "all_raw_fail": raw_fail == cases,
            "all_compiled_pass": compiled_pass == cases,
            "metric_key": metric_key,
        }
        aggregate_cases += cases
        aggregate_raw += raw_fail
        aggregate_compiled += compiled_pass

    result = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "interpretation": "released RE10K-trained checkpoints evaluated OOD on the same frozen 21 DL3DV scenes; passive-unit correctness only, not standard reconstruction quality",
        },
        "models": summary,
        "aggregate": {
            "cases": aggregate_cases,
            "raw_rgb_failures": aggregate_raw,
            "compiled_rgb_successes": aggregate_compiled,
            "all_raw_fail": aggregate_raw == aggregate_cases,
            "all_compiled_pass": aggregate_compiled == aggregate_cases,
        },
        "evidence_files": evidence,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

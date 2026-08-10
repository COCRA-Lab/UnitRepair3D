#!/usr/bin/env python3
"""Summarize the isolated 0.25x/0.5x/2x/4x fixed-21-scene extension.

No thresholds are selected from these runs. DepthSplat and MVSplat reuse the
acceptance thresholds frozen for their original 0.5x/2x 21-scene protocols;
F4Splat reuses the thresholds already embedded in its runner.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "crossscale_025_4x"
SCALES = [0.25, 0.5, 2.0, 4.0]


def load(p):
    return json.loads(Path(p).read_text())


def flatten_pair(model: str, raw_pattern: str, comp_pattern: str, metric: str):
    raw_files = sorted(glob.glob(str(BASE / model / raw_pattern)))
    comp_files = sorted(glob.glob(str(BASE / model / comp_pattern)))
    if len(raw_files) != 7 or len(comp_files) != 7:
        raise RuntimeError(f"{model}: expected 7 raw+compiled files, got {len(raw_files)}/{len(comp_files)}")
    def f(files):
        out = {}
        for p in files:
            d = load(p)
            if sorted(float(x) for x in d["metadata"]["scales"]) != SCALES:
                raise RuntimeError(f"{p}: wrong scale protocol")
            for row in d["rows"]:
                for s, m in row["scales"].items():
                    out[(row["scene"], float(s))] = float(m[metric])
        return out
    raw, comp = f(raw_files), f(comp_files)
    if set(raw) != set(comp) or len(raw) != 84:
        raise RuntimeError(f"{model}: expected matched 84 cases")
    return raw, comp


def describe(raw: dict, comp: dict, raw_threshold: float, comp_threshold: float):
    keys = sorted(raw)
    rv = [raw[k] for k in keys]
    cv = [comp[k] for k in keys]
    ratios = [raw[k] / max(comp[k], 1e-12) for k in keys]
    return {
        "cases": len(keys),
        "raw_failures": sum(x > raw_threshold for x in rv),
        "compiled_successes": sum(x < comp_threshold for x in cv),
        "raw_rgb_mae": {"min": min(rv), "median": median(rv), "max": max(rv)},
        "compiled_rgb_mae": {"min": min(cv), "median": median(cv), "max": max(cv)},
        "casewise_raw_over_compiled_ratio": {"min": min(ratios), "median": median(ratios), "max": max(ratios)},
        "thresholds_reused_from_frozen_protocol": {"raw_failure_mae_gt": raw_threshold, "compiled_success_mae_lt": comp_threshold},
    }


def f4_summary():
    files = sorted(glob.glob(str(BASE / "f4splat" / "f4splat_compiled_*.json")))
    if len(files) != 7:
        raise RuntimeError(f"F4Splat: expected 7 files, got {len(files)}")
    raw, comp, builtin_ok = {}, {}, {}
    native_max = 0.0
    for p in files:
        d = load(p)
        if sorted(float(x) for x in d["metadata"]["scales"]) != SCALES:
            raise RuntimeError(f"{p}: wrong scale protocol")
        for row in d["rows"]:
            native_max = max(native_max, *(float(x) for x in row["native_identity"].values()))
            for s in row["raw"]:
                key = (row["scene"], float(s))
                raw[key] = float(row["raw"][s]["render_mae"])
                comp[key] = float(row["compiled"][s]["render_mae"])
                c = row["checks"][s]
                builtin_ok[key] = bool(c["raw_render_failure"] and c["compiled_render_success"])
    if len(raw) != 84:
        raise RuntimeError("F4Splat: expected 84 cases")
    out = describe(raw, comp, 0.01, 1e-5)
    out["all_builtin_checks_pass"] = all(builtin_ok.values())
    out["native_identity_max_abs"] = native_max
    return out


def main():
    ds_prereg = load(ROOT / "experiments" / "dl3dv_rgb_prevalence_prereg.json")
    mv_prereg = load(ROOT / "experiments" / "mvsplat_21scene_unit_gcg_prereg.json")
    ds_raw, ds_comp = flatten_pair("depthsplat", "depthsplat_raw_*.json", "depthsplat_compiled_*.json", "mae_mean")
    mv_raw, mv_comp = flatten_pair("mvsplat", "mvsplat_raw_*.json", "mvsplat_compiled_*.json", "rgb_mae_mean")
    ds = describe(ds_raw, ds_comp, float(ds_prereg["thresholds"]["raw_failure_mae_gt"]), float(ds_prereg["thresholds"]["repair_success_mae_lt"]))
    mv = describe(mv_raw, mv_comp, float(mv_prereg["thresholds"]["raw_rgb_failure_mae_gt"]), float(mv_prereg["thresholds"]["repair_rgb_success_mae_lt"]))
    f4 = f4_summary()
    models = {"DepthSplat": ds, "MVSplat": mv, "F4Splat": f4}
    aggregate_cases = sum(x["cases"] for x in models.values())
    aggregate_raw = sum(x["raw_failures"] for x in models.values())
    aggregate_comp = sum(x["compiled_successes"] for x in models.values())
    payload = {
        "protocol": {
            "manifest": "experiments/dl3dv_prevalence_manifest.json",
            "physical_scenes": 21,
            "scales": SCALES,
            "models": 3,
            "case_definition": "model x physical scene x non-native scale",
            "threshold_policy": "reuse model-specific thresholds frozen before the original 21-scene 0.5x/2x evaluations; no crossscale-specific threshold tuning",
        },
        "models": models,
        "aggregate": {
            "cases": aggregate_cases,
            "raw_failures": aggregate_raw,
            "compiled_successes": aggregate_comp,
            "all_raw_fail": aggregate_raw == aggregate_cases == 252,
            "all_compiled_pass": aggregate_comp == aggregate_cases == 252,
        },
    }
    if not payload["aggregate"]["all_raw_fail"] or not payload["aggregate"]["all_compiled_pass"]:
        raise AssertionError(payload["aggregate"])
    out = ROOT / "results" / "crossscale_21scene_summary.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

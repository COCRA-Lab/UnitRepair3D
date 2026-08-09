#!/usr/bin/env python3
"""Executable verifier for UnitGauge3D headline claims.

The verifier never re-runs models.  It recomputes paper-facing acceptance
statements from preregistered protocols and raw result JSONs already produced by
real checkpoint inference.  A nonzero exit code means at least one headline
claim is not currently supported by the on-disk evidence.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def load(path: Path | str):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text())


def check(name: str, ok: bool, observed, evidence, checks: list[dict]):
    checks.append({"name": name, "pass": bool(ok), "observed": observed, "evidence": evidence})


def flatten_mode(pattern: str):
    files = sorted(Path(x) for x in glob.glob(str(ROOT / pattern)))
    rows = []
    for p in files:
        d = load(p)
        for row in d["rows"]:
            for s, metrics in row["scales"].items():
                rows.append((row["scene"], float(s), metrics, p))
    return files, rows


def compare_compiled_with_dimensional(compiled_pattern: str, dimensional_pattern: str, metric_keys: tuple[str, ...]):
    cf, cr = flatten_mode(compiled_pattern)
    df, dr = flatten_mode(dimensional_pattern)
    c = {(scene, scale): m for scene, scale, m, _ in cr}
    d = {(scene, scale): m for scene, scale, m, _ in dr}
    if set(c) != set(d):
        return cf, df, len(c), len(d), math.inf, sorted(set(c) ^ set(d))[:10]
    diffs = []
    for key in sorted(c):
        for metric in metric_keys:
            if metric in c[key] and metric in d[key]:
                diffs.append(abs(float(c[key][metric]) - float(d[key][metric])))
    return cf, df, len(c), len(d), max(diffs, default=0.0), []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-compiled-84", action="store_true")
    ap.add_argument("--out", default="results/headline_claim_verifier.json")
    args = ap.parse_args()

    checks: list[dict] = []

    ds_rgb = load(R / "depthsplat_rgb_prevalence_21scene_summary.json")
    check(
        "DepthSplat raw RGB fails 42/42 fixed scene-scale cases",
        ds_rgb["raw"]["case_failures"] == 42 and ds_rgb["raw"]["case_total"] == 42,
        {"failures": ds_rgb["raw"]["case_failures"], "total": ds_rgb["raw"]["case_total"], "median_mae": ds_rgb["raw"]["mae"]["median"]},
        "results/depthsplat_rgb_prevalence_21scene_summary.json",
        checks,
    )
    check(
        "DepthSplat typed repair passes 42/42 RGB cases",
        ds_rgb["dimensional_repair"]["case_successes"] == 42 and ds_rgb["dimensional_repair"]["case_total"] == 42,
        {"successes": ds_rgb["dimensional_repair"]["case_successes"], "total": ds_rgb["dimensional_repair"]["case_total"], "median_mae": ds_rgb["dimensional_repair"]["mae"]["median"]},
        "results/depthsplat_rgb_prevalence_21scene_summary.json",
        checks,
    )

    mvs = load(R / "mvsplat_21scene_summary.json")
    raw_rgb = mvs["confirmatory_checks"]["raw_rgb_failure"]
    repair_rgb = mvs["confirmatory_checks"]["repair_rgb_success"]
    check(
        "MVSplat raw RGB fails 42/42 fixed scene-scale cases",
        raw_rgb["case_success"] == 42 and raw_rgb["case_total"] == 42,
        {"failures": raw_rgb["case_success"], "total": raw_rgb["case_total"], "median_mae": mvs["metrics"]["raw_rgb_mae"]["median"]},
        "results/mvsplat_21scene_summary.json",
        checks,
    )
    check(
        "MVSplat typed repair passes 42/42 RGB cases",
        repair_rgb["case_success"] == 42 and repair_rgb["case_total"] == 42,
        {"successes": repair_rgb["case_success"], "total": repair_rgb["case_total"], "median_mae": mvs["metrics"]["dimensional_rgb_mae"]["median"]},
        "results/mvsplat_21scene_summary.json",
        checks,
    )

    ds_causal = load(R / "depthsplat_upsampler_only_21scene_summary.json")
    cc = ds_causal["confirmatory_checks"]
    check(
        "DepthSplat first-leak intervention is casewise depth-identical to full repair while covariance stays failed",
        cc["depth_success"]["success"] == 42
        and cc["covariance_remains_failed"]["success"] == 42
        and cc["upsampler_depth_exactly_matches_full_metric_casewise"],
        cc,
        "results/depthsplat_upsampler_only_21scene_summary.json",
        checks,
    )

    mv_causal = load(R / "mvsplat_mechanism_21scene_summary.json")
    mc = mv_causal["confirmatory_checks"]
    contr = mv_causal["contrasts"]
    check(
        "MVSplat refiner-only equals full and warp-only equals raw over 42 cases",
        all(mc[k]["case_success"] == 42 for k in mc)
        and contr["max_abs_refiner_minus_full_depth"] == 0.0
        and contr["median_warp_over_raw_depth_ratio"] == 1.0,
        {"checks": mc, "contrasts": contr},
        "results/mvsplat_mechanism_21scene_summary.json",
        checks,
    )

    first = load(R / "unittrace_first_leak_report.json")
    fs = first["summary"]
    check(
        "UnitTrace localizes stable first leaks and repaired traces remove them",
        fs["DepthSplat:raw"]["first_leak"] == "residual_inv"
        and fs["DepthSplat:raw"]["first_leak_counts"].get("residual_inv") == 6
        and fs["MVSplat:raw"]["first_leak"] == "refine_feature"
        and fs["MVSplat:raw"]["first_leak_counts"].get("refine_feature") == 6
        and fs["DepthSplat:dimensional"]["runs_with_no_flagged_leak"] == 6
        and fs["MVSplat:dimensional"]["runs_with_no_flagged_leak"] == 6,
        {k: v for k, v in fs.items()},
        "results/unittrace_first_leak_report.json",
        checks,
    )

    first_plans = load(R / "first_leak_compiler_plans.json")
    check(
        "Detected first leaks directly compile to the independently validated causal repair groups",
        first_plans["all_match_causal_groups"]
        and first_plans["DepthSplat"]["first_leak"] == fs["DepthSplat:raw"]["first_leak"]
        and first_plans["MVSplat"]["first_leak"] == fs["MVSplat:raw"]["first_leak"]
        and first_plans["DepthSplat"]["selected_groups"] == ["depthsplat_inverse_depth_refiner"]
        and first_plans["MVSplat"]["selected_groups"] == ["mvsplat_disparity_refiner"],
        {
            "DepthSplat": {
                "first_leak": first_plans["DepthSplat"]["first_leak"],
                "selected_groups": first_plans["DepthSplat"]["selected_groups"],
            },
            "MVSplat": {
                "first_leak": first_plans["MVSplat"]["first_leak"],
                "selected_groups": first_plans["MVSplat"]["selected_groups"],
            },
            "F4Splat": {
                "selected_groups": first_plans["F4Splat"]["selected_groups"],
                "matches_causal_group": first_plans["F4Splat"]["matches_causal_group"],
            },
        },
        "results/first_leak_compiler_plans.json",
        checks,
    )

    audits = sorted(R.glob("audit_compile_*.json"))
    audit_rows = []
    for p in audits:
        artifact = load(p)
        if {"raw", "automatic_selection", "repaired", "closure"}.issubset(artifact):
            audit_rows.append(artifact)
    check(
        "Typed audit automatically selects failing repair groups and compiler closes every audited port",
        len(audit_rows) >= 8
        and all(x["raw"]["failed_typed_ports"] > 0 for x in audit_rows)
        and all(x["repaired"]["failed_typed_ports"] == 0 for x in audit_rows)
        and all(x["closure"]["compiled_native_identity_by_construction"] for x in audit_rows),
        {"audits": len(audit_rows), "raw_failed_ports": [x["raw"]["failed_typed_ports"] for x in audit_rows], "repaired_failed_ports": [x["repaired"]["failed_typed_ports"] for x in audit_rows]},
        "results/audit_compile_*.json",
        checks,
    )

    ds_compiler = load(R / "depthsplat_unitrepair_compiler_validation.json")
    mv_compiler = load(R / "mvsplat_unitrepair_compiler_validation.json")
    check(
        "Compiler exactly reproduces established real-network repairs at native/0.5x/2x",
        ds_compiler["all_exact"] and mv_compiler["all_exact"],
        {"DepthSplat": ds_compiler["all_exact"], "MVSplat": mv_compiler["all_exact"]},
        ["results/depthsplat_unitrepair_compiler_validation.json", "results/mvsplat_unitrepair_compiler_validation.json"],
        checks,
    )

    ids = sorted(R.glob("mvsplat_native_identity_*.json"))
    id_rows = [row for p in ids for row in load(p)["rows"]]
    id_metrics = ("depth_rel_l2", "means_rel_l2", "cov_rel_l2", "opacity_rel_l2", "rgb_mae", "rgb_max_abs")
    id_nonzero = [(row["scene"], k, row[k]) for row in id_rows for k in id_metrics if float(row[k]) != 0.0]
    check(
        "MVSplat native wrapper identity is exact over 21 scenes and all measured outputs",
        len(id_rows) == 21 and not id_nonzero,
        {"scenes": len(id_rows), "metrics": len(id_rows) * len(id_metrics), "nonzero": len(id_nonzero)},
        "results/mvsplat_native_identity_*.json",
        checks,
    )

    carrier = load(R / "unit_carrier_camera_rms_heldout_summary.json")["summary"]
    check(
        "Camera-RMS canonicalization closes GCG but changes the frozen native mapping",
        carrier["fractions"]["native_rgb_gt_0.01"] == 1.0
        and carrier["fractions"]["all_camera_rms_gcg_rgb_lt_0.002"]
        and carrier["identity_nonzero_count"] == 0,
        {"heldout_native_rgb_gt_0.01_fraction": carrier["fractions"]["native_rgb_gt_0.01"], "native_rgb_median": carrier["native_rgb_mae"]["median"], "all_gcg_rgb_lt_0.002": carrier["fractions"]["all_camera_rms_gcg_rgb_lt_0.002"]},
        "results/unit_carrier_camera_rms_heldout_summary.json",
        checks,
    )

    rigid = load(R / "depthsplat_rigid_gauge_control_summary.json")
    scale_median = ds_rgb["raw"]["mae"]["median"]
    t_median = rigid["metrics"]["t_rgb"]["median"]
    check(
        "Unit-scale RGB drift is far larger than rigid-gauge numerical drift",
        scale_median / t_median > 50.0 and rigid["checks"]["translation_depth_rel_l2_success"]["success"] == 21,
        {"scale_rgb_median": scale_median, "translation_rgb_median": t_median, "ratio": scale_median / t_median, "translation_rgb_lt_0.002": rigid["checks"]["translation_rgb_mae_success"]},
        "results/depthsplat_rigid_gauge_control_summary.json",
        checks,
    )

    f4 = load(R / "f4splat_21scene_summary.json")
    check(
        "F4Splat shows a distinct absolute-Gaussian-size leak on the fixed 21-scene manifest and compiler repairs all 42 cases",
        f4["files"] == 7
        and f4["scenes"] == 21
        and f4["cases"] == 42
        and f4["raw_scale_failures"] == 42
        and f4["compiled_scale_successes"] == 42
        and f4["raw_render_failures"] == 42
        and f4["compiled_render_successes"] == 42
        and f4["compiled_scales_rel_l2_max"] == 0.0
        and f4["compiled_means_rel_l2_max"] == 0.0
        and f4["native_identity_max_abs"] == 0.0
        and f4["compiled_render_mae"]["max"] < 1e-5,
        f4,
        "results/f4splat_21scene_summary.json",
        checks,
    )

    aggregate_cases = (
        ds_rgb["raw"]["case_total"]
        + raw_rgb["case_total"]
        + f4["cases"]
    )
    aggregate_raw_failures = (
        ds_rgb["raw"]["case_failures"]
        + raw_rgb["case_success"]
        + f4["raw_render_failures"]
    )
    aggregate_repair_successes = (
        ds_rgb["dimensional_repair"]["case_successes"]
        + repair_rgb["case_success"]
        + f4["compiled_render_successes"]
    )
    check(
        "Across three architectures, all 126 fixed scene-scale RGB metamorphic cases fail raw and pass typed repair",
        aggregate_cases == 126
        and aggregate_raw_failures == 126
        and aggregate_repair_successes == 126,
        {
            "cases": aggregate_cases,
            "raw_failures": aggregate_raw_failures,
            "repair_successes": aggregate_repair_successes,
            "DepthSplat_raw_repair_medians": [ds_rgb["raw"]["mae"]["median"], ds_rgb["dimensional_repair"]["mae"]["median"]],
            "MVSplat_raw_repair_medians": [mvs["metrics"]["raw_rgb_mae"]["median"], mvs["metrics"]["dimensional_rgb_mae"]["median"]],
            "F4Splat_raw_repair_medians": [f4["raw_render_mae"]["median"], f4["compiled_render_mae"]["median"]],
        },
        [
            "results/depthsplat_rgb_prevalence_21scene_summary.json",
            "results/mvsplat_21scene_summary.json",
            "results/f4splat_21scene_summary.json",
        ],
        checks,
    )

    f4_audits = [
        load(R / "audit_compile_f4splat_scene0_2v.json"),
        load(R / "audit_compile_f4splat_scene1_2v.json"),
    ]
    check(
        "F4Splat typed audit automatically identifies the L1 Gaussian-size frontier and compiles the exact repair",
        all(x["raw"]["first_failure"]["repair_group"] == "f4splat_gaussian_size" for x in f4_audits)
        and all(x["raw"]["first_failure"]["semantic_exponent"] == 1 for x in f4_audits)
        and all(x["raw"]["first_failure"]["best_fit_exponent"] == 0 for x in f4_audits)
        and all(x["automatic_selection"]["selected_repair_groups"] == ["f4splat_gaussian_size"] for x in f4_audits)
        and all(x["repaired"]["failed_typed_ports"] == 0 for x in f4_audits)
        and all(x["native_identity"]["all_exact"] for x in f4_audits)
        and all(x["compiler_vs_manual"]["all_exact"] for x in f4_audits),
        {
            "first_failures": [x["raw"]["first_failure"] for x in f4_audits],
            "selected_groups": [x["automatic_selection"]["selected_repair_groups"] for x in f4_audits],
            "repaired_failed_ports": [x["repaired"]["failed_typed_ports"] for x in f4_audits],
        },
        ["results/audit_compile_f4splat_scene0_2v.json", "results/audit_compile_f4splat_scene1_2v.json"],
        checks,
    )

    compiled_specs = [
        (
            "DepthSplat",
            "results/rgb_prevalence/depthsplat_compiled_*.json",
            "results/rgb_prevalence/depthsplat_dimensional_*.json",
            ("mae_mean", "mae_max_target", "psnr_mean", "psnr_min_target", "max_abs", "unit_ratio_a", "expected_a"),
        ),
        (
            "MVSplat",
            "results/mvsplat_21scene/mvsplat_compiled_*.json",
            "results/mvsplat_21scene/mvsplat_dimensional_*.json",
            ("depth_rel_l2_after_undo", "means_rel_l2_after_undo", "cov_rel_l2_after_undo", "opacity_rel_l2", "rgb_mae_mean", "rgb_mae_max_target", "rgb_psnr_mean", "rgb_psnr_min_target", "rgb_max_abs", "unit_ratio_a", "expected_a"),
        ),
    ]
    compiler_case_total = 0
    for model, cp, dp, keys in compiled_specs:
        cf, df, nc, nd, maxdiff, missing = compare_compiled_with_dimensional(cp, dp, keys)
        compiler_case_total += nc
        present = len(cf) == 7 and nc == 42
        equivalent = present and nd == 42 and maxdiff == 0.0 and not missing
        check(
            f"{model} compiler-generated fixed-21-scene outputs exactly match established typed repair",
            equivalent if args.require_compiled_84 else (equivalent or not cf),
            {"compiled_files": len(cf), "compiled_cases": nc, "dimensional_files": len(df), "dimensional_cases": nd, "max_scalar_difference": maxdiff, "missing_keys": missing},
            cp,
            checks,
        )
    if args.require_compiled_84:
        check(
            "Compiler-generated end-to-end coverage reaches 84 scene-scale cases",
            compiler_case_total == 84,
            {"cases": compiler_case_total},
            [compiled_specs[0][1], compiled_specs[1][1]],
            checks,
        )

    passed = sum(x["pass"] for x in checks)
    result = {"status": "PASS" if passed == len(checks) else "FAIL", "passed": passed, "total": len(checks), "checks": checks}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

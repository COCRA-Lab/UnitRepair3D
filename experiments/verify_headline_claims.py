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
import hashlib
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


def live_source_anchor_matches(anchor: dict) -> bool:
    """Revalidate a pinned external-source anchor when its source tree exists.

    Public/CI clones intentionally do not vendor ``third_party`` repositories.
    In that case the committed source-inventory artifact remains the
    repository-only evidence. Full reproduction checkouts get a stricter live
    SHA256 + snippet check automatically.
    """
    path = ROOT / anchor["path"]
    if not path.exists():
        return True
    raw = path.read_bytes()
    text = raw.decode(errors="replace")
    return (
        hashlib.sha256(raw).hexdigest() == anchor["sha256"]
        and anchor["required_snippet"] in text
    )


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

    crossscale = load(R / "crossscale_21scene_summary.json")
    check(
        "Four-scale extension gives 252/252 raw failures and 252/252 compiler successes without retuning thresholds",
        crossscale["aggregate"]["cases"] == 252
        and crossscale["aggregate"]["raw_failures"] == 252
        and crossscale["aggregate"]["compiled_successes"] == 252
        and crossscale["aggregate"]["all_raw_fail"]
        and crossscale["aggregate"]["all_compiled_pass"]
        and all(crossscale["models"][m]["cases"] == 84 for m in ("DepthSplat", "MVSplat", "F4Splat")),
        {
            "aggregate": crossscale["aggregate"],
            "per_model": {
                m: {
                    "cases": crossscale["models"][m]["cases"],
                    "raw_median": crossscale["models"][m]["raw_rgb_mae"]["median"],
                    "compiled_median": crossscale["models"][m]["compiled_rgb_mae"]["median"],
                    "compiled_max": crossscale["models"][m]["compiled_rgb_mae"]["max"],
                }
                for m in ("DepthSplat", "MVSplat", "F4Splat")
            },
        },
        "results/crossscale_21scene_summary.json",
        checks,
    )

    multicheckpoint = load(R / "multicheckpoint_unit_evidence_summary.json")
    check(
        "Five released checkpoint instances across three architectures give 420/420 raw RGB failures and 420/420 compiled successes on the same frozen 21-scene four-scale protocol",
        multicheckpoint["metadata"]["architectures"] == 3
        and multicheckpoint["metadata"]["released_checkpoint_instances"] == 5
        and multicheckpoint["metadata"]["physical_scenes"] == 21
        and multicheckpoint["aggregate"]["cases"] == 420
        and multicheckpoint["aggregate"]["raw_rgb_failures"] == 420
        and multicheckpoint["aggregate"]["compiled_rgb_successes"] == 420
        and multicheckpoint["aggregate"]["all_raw_fail"]
        and multicheckpoint["aggregate"]["all_compiled_pass"]
        and len(multicheckpoint["checkpoint_instances"]) == 5,
        {
            "metadata": multicheckpoint["metadata"],
            "aggregate": multicheckpoint["aggregate"],
            "per_checkpoint": {
                name: {
                    "cases": row["cases"],
                    "raw_median": row["raw_rgb_mae"]["median"],
                    "compiled_median": row["compiled_rgb_mae"]["median"],
                }
                for name, row in multicheckpoint["checkpoint_instances"].items()
            },
        },
        "results/multicheckpoint_unit_evidence_summary.json",
        checks,
    )

    re10k = load(R / "re10k_cross_arch_unit_summary.json")
    check(
        "Matched RE10K four-scale extension gives 16/16 raw failures and 16/16 compiler successes across two architectures",
        re10k["aggregate"]["cases"] == 16
        and re10k["aggregate"]["raw_rgb_failures"] == 16
        and re10k["aggregate"]["compiled_rgb_successes"] == 16
        and re10k["aggregate"]["all_raw_fail"]
        and re10k["aggregate"]["all_compiled_pass"]
        and re10k["DepthSplat_compiler_vs_legacy_dimensional"]["max_abs_rgb_mae_difference_across_separate_runs"] < 1e-8,
        {
            "aggregate": re10k["aggregate"],
            "DepthSplat": re10k["DepthSplat"],
            "MVSplat": re10k["MVSplat"],
            "provenance": re10k["protocol"]["important_provenance"],
        },
        "results/re10k_cross_arch_unit_summary.json",
        checks,
    )

    tok = load(R / "tokengs_21scene_boundary_summary.json")
    tok_checks = tok["preregistered_checks"]
    check(
        "TokenGS 21-scene control shows canonicalization can close all 84 scale cases while violating native identity on all 21 scenes",
        tok["metadata"]["scenes"] == 21
        and tok["metadata"]["scene_scale_cases"] == 84
        and tok_checks["constant_raw_failure"] == {"pass": 84, "total": 84}
        and tok_checks["distance_rgb_success"] == {"pass": 84, "total": 84}
        and tok_checks["distance_means_success"] == {"pass": 84, "total": 84}
        and tok_checks["distance_scales_success"] == {"pass": 84, "total": 84}
        and tok_checks["native_intervention_material"] == {"pass": 21, "total": 21}
        and tok_checks["all_preregistered_case_checks_pass"]
        and tok_checks["all_native_interventions_material"],
        {
            "cases": tok["metadata"]["scene_scale_cases"],
            "constant_rgb_rel_l2": tok["effect_sizes"]["constant_rgb_rel_l2"],
            "distance_rgb_rel_l2": tok["effect_sizes"]["distance_rgb_rel_l2"],
            "native_intervention_rgb_rel_l2": tok["effect_sizes"]["native_distance_intervention_rgb_rel_l2"],
            "checks": tok_checks,
        },
        "results/tokengs_21scene_boundary_summary.json",
        checks,
    )

    tok_dual = load(R / "tokengs_dual_canonicalizer_summary.json")
    tok_dual_checks = tok_dual["checks"]
    tok_dual_effect = tok_dual["effect_sizes"]
    check(
        "TokenGS demonstrates equivariance non-identifiability: two distinct repository-supported canonicalizers each close all 84 scale cases while all three native pairwise mappings differ materially on 21/21 scenes",
        tok_dual["all_pass"]
        and tok_dual["metadata"]["scenes"] == 21
        and tok_dual["metadata"]["scene_scale_cases_per_canonicalizer"] == 84
        and tok_dual["metadata"]["canonicalizer_scene_scale_evaluations"] == 168
        and tok_dual["canonicalizer_checks"] == {
            "distance_rgb": 84,
            "distance_means": 84,
            "distance_scales": 84,
            "bound_rgb": 84,
            "bound_means": 84,
            "bound_scales": 84,
        }
        and tok_dual["native_material_counts"] == {
            "constant_vs_distance": 21,
            "constant_vs_bound": 21,
            "distance_vs_bound": 21,
        }
        and tok_dual_effect["distance_rgb_rel_l2"]["max"] < 0.005
        and tok_dual_effect["bound_rgb_rel_l2"]["max"] < 0.005
        and tok_dual_effect["distance_means_rel_l2"]["max"] < 0.005
        and tok_dual_effect["bound_means_rel_l2"]["max"] < 0.005
        and tok_dual_effect["distance_scales_rel_l2"]["max"] < 0.005
        and tok_dual_effect["bound_scales_rel_l2"]["max"] < 0.005
        and tok_dual_effect["native_rgb_rel_l2"]["constant_vs_distance"]["min"] > 0.02
        and tok_dual_effect["native_rgb_rel_l2"]["constant_vs_bound"]["min"] > 0.02
        and tok_dual_effect["native_rgb_rel_l2"]["distance_vs_bound"]["min"] > 0.02
        and tok_dual_effect["factor_ratios"]["bound_over_distance"]["min"] > 2.0
        and all(tok_dual_checks.values()),
        {
            "canonicalizer_checks": tok_dual["canonicalizer_checks"],
            "native_material_counts": tok_dual["native_material_counts"],
            "canonicalizer_orbit_errors": {
                "distance_rgb": tok_dual_effect["distance_rgb_rel_l2"],
                "bound_rgb": tok_dual_effect["bound_rgb_rel_l2"],
            },
            "native_pairwise_rgb": tok_dual_effect["native_rgb_rel_l2"],
            "factor_ratios": tok_dual_effect["factor_ratios"],
            "claim_boundary": tok_dual["metadata"]["claim_boundary"],
        },
        [
            "experiments/tokengs_dual_canonicalizer_protocol.json",
            "experiments/tokengs_dual_canonicalizer.py",
            "results/tokengs_dual_canonicalizer/*.json",
            "results/tokengs_dual_canonicalizer_summary.json",
        ],
        checks,
    )

    multiview = load(R / "multiview_compiler_portability_summary.json")
    check(
        "Unchanged declarative contracts port from 2-view to preregistered 4/6-view real inference with exact native identity",
        multiview["all_pass"]
        and multiview["observed_certificates"] == 8
        and multiview["observed_scale_cases"] == 16
        and multiview["metadata"]["independent_physical_scenes"] == 2
        and multiview["all_spec_hashes_unchanged"]
        and multiview["all_native_identity_exact"]
        and multiview["all_raw_rgb_fail"]
        and multiview["all_compiled_pass"]
        and all(multiview["models"][m]["view_counts"] == [4, 6] for m in ("depthsplat", "mvsplat"))
        and all(multiview["models"][m]["scale_cases"] == 8 for m in ("depthsplat", "mvsplat")),
        {
            "certificates": multiview["observed_certificates"],
            "scale_cases": multiview["observed_scale_cases"],
            "independent_physical_scenes": multiview["metadata"]["independent_physical_scenes"],
            "DepthSplat": multiview["models"]["depthsplat"],
            "MVSplat": multiview["models"]["mvsplat"],
        },
        "results/multiview_compiler_portability_summary.json",
        checks,
    )

    dl99 = load(R / "dl3dv_99scene_summary.json")
    check(
        "Frozen 99-independent-scene DL3DV extension gives 594/594 raw failures and 594/594 compiler successes across three architectures",
        dl99["all_pass"]
        and dl99["metadata"]["independent_physical_scenes"] == 99
        and dl99["metadata"]["architectures"] == 3
        and dl99["aggregate"] == {
            "raw_scene_scale_evaluations": 594,
            "compiled_scene_scale_evaluations": 594,
            "expected_per_condition": 594,
        }
        and all(dl99["models"][m]["scene_scale_cases"] == 198 for m in ("DepthSplat", "MVSplat", "F4Splat"))
        and all(dl99["models"][m]["raw_case_failures"]["pass"] == 198 for m in ("DepthSplat", "MVSplat", "F4Splat"))
        and all(dl99["models"][m]["compiled_case_successes"]["pass"] == 198 for m in ("DepthSplat", "MVSplat", "F4Splat"))
        and all(dl99["models"][m]["raw_both_scales_scene_failures"]["pass"] == 99 for m in ("DepthSplat", "MVSplat", "F4Splat"))
        and all(dl99["models"][m]["compiled_both_scales_scene_successes"]["pass"] == 99 for m in ("DepthSplat", "MVSplat", "F4Splat")),
        {
            "metadata": dl99["metadata"],
            "aggregate": dl99["aggregate"],
            "per_model": {
                m: {
                    "raw_case_failures": dl99["models"][m]["raw_case_failures"],
                    "compiled_case_successes": dl99["models"][m]["compiled_case_successes"],
                    "raw_both_scales_scene_failures": dl99["models"][m]["raw_both_scales_scene_failures"],
                    "compiled_both_scales_scene_successes": dl99["models"][m]["compiled_both_scales_scene_successes"],
                }
                for m in ("DepthSplat", "MVSplat", "F4Splat")
            },
        },
        "results/dl3dv_99scene_summary.json",
        checks,
    )

    instant = load(R / "instant_nurec_unit_carrier.json")
    check(
        "Released Instant-NuRec PA-front exposes an explicit L^-1 checkpoint-unit carrier that the generic compiler transports over four scales with exact native identity",
        instant["all_pass"]
        and instant["strict_checkpoint_load"]
        and instant["native_identity"]["exact"]
        and instant["metadata"]["checkpoint_sha256"] == "a3b707342cc12d910383f14c8bad4445dcaf42623ce2044394cf53693dfea94b"
        and instant["metadata"]["dataset_role"].startswith("OOD passive-unit correctness")
        and instant["compiler"]["derived_exponents"]["inverse_world_length"] == -1
        and instant["compiler"]["conversion_count"] == 1
        and instant["compiler"]["identity_certificate"]["exact_identity_by_construction"]
        and instant["compiled_typed_carrier_scale_pass"] == {"0.25": True, "0.5": True, "2.0": True, "4.0": True}
        and all(max(
            instant["compiled_typed_carrier"][s]["scales_rel_l2_after_undo"],
            instant["compiled_typed_carrier"][s]["rotation_max_abs"],
            instant["compiled_typed_carrier"][s]["rgb_max_abs"],
            instant["compiled_typed_carrier"][s]["opacity_max_abs"],
        ) <= 1e-5 for s in ("0.25", "0.5", "2.0", "4.0")),
        {
            "model": instant["metadata"]["model"],
            "scene": instant["metadata"]["scene"],
            "runtime": [instant["metadata"]["torch_version"], instant["metadata"]["cuda_version"]],
            "native_identity": instant["native_identity"],
            "compiler": instant["compiler"],
            "scale_pass": instant["compiled_typed_carrier_scale_pass"],
        },
        "results/instant_nurec_unit_carrier.json",
        checks,
    )

    instant_eq = load(R / "instant_nurec_compiler_equivalence.json")
    check(
        "Instant-NuRec scalar-carrier compiler is tensor-exact to the preregistered manual typed action at native gauge and all four passive unit scales",
        instant_eq["all_pass"]
        and instant_eq["strict_checkpoint_load"]
        and instant_eq["native_compiler_identity"]["all_equal"]
        and instant_eq["all_manual_vs_compiler_equal"]
        and instant_eq["all_attribute_restored"]
        and instant_eq["repair_plan"]["conversion_count"] == 1
        and instant_eq["repair_plan"]["identity_certificate"]["exact_identity_by_construction"]
        and set(instant_eq["scale_rows"]) == {"0.25", "0.5", "2.0", "4.0"}
        and all(r["manual_vs_compiler"]["all_equal"] and r["attribute_restored_after_forward"] for r in instant_eq["scale_rows"].values()),
        {
            "native_compiler_identity": instant_eq["native_compiler_identity"],
            "all_manual_vs_compiler_equal": instant_eq["all_manual_vs_compiler_equal"],
            "all_attribute_restored": instant_eq["all_attribute_restored"],
            "repair_plan": instant_eq["repair_plan"],
        },
        "results/instant_nurec_compiler_equivalence.json",
        checks,
    )

    acid_author = load(R / "acid_author_release_crosscheck.json")
    check(
        "All 20 frozen ACID cohort chunks are byte-for-byte identical to the author-released lhmd/acid_torch test objects",
        acid_author["all_20_match"]
        and acid_author["author_dataset"] == "lhmd/acid_torch"
        and len(acid_author["selected_chunk_comparison"]) == 20
        and all(r["status"] == "MATCH" and r["frozen_bytes"] == r["author_bytes"] and r["frozen_sha256"] == r["author_sha256"] for r in acid_author["selected_chunk_comparison"]),
        {
            "author_dataset": acid_author["author_dataset"],
            "tree_entries": acid_author["tree_entries"],
            "matched_chunks": sum(r["status"] == "MATCH" for r in acid_author["selected_chunk_comparison"]),
        },
        "results/acid_author_release_crosscheck.json",
        checks,
    )

    acid = load(R / "acid_94scene_summary.json")
    acid_sens = load(R / "acid_visual_geometric_sensitivity.json")
    check(
        "ACID 94-scene cross-dataset audit preserves the failed posed-model raw-RGB prevalence preregistration while compiler closure and native identity succeed on every case",
        not acid["all_pass"]
        and acid["all_complete"]
        and acid["all_scene_sets_exact"]
        and acid["all_native_identity_exact"]
        and acid["metadata"]["independent_physical_scenes"] == 94
        and acid["aggregate"] == {
            "raw_scene_scale_evaluations": 564,
            "compiled_scene_scale_evaluations": 564,
            "expected_per_condition": 564,
        }
        and acid["models"]["depthsplat"]["raw_case_failures"]["pass"] == 123
        and acid["models"]["depthsplat"]["raw_case_failures"]["total"] == 188
        and acid["models"]["mvsplat"]["raw_case_failures"]["pass"] == 130
        and acid["models"]["mvsplat"]["raw_case_failures"]["total"] == 188
        and acid["models"]["f4splat"]["raw_case_failures"]["pass"] == 188
        and not acid["models"]["depthsplat"]["acceptance_pass"]
        and not acid["models"]["mvsplat"]["acceptance_pass"]
        and acid["models"]["f4splat"]["acceptance_pass"]
        and all(
            acid["models"][m]["compiled_case_successes"]["pass"] == 188
            and acid["models"][m]["compiled_case_successes"]["total"] == 188
            and acid["models"][m]["compiled_case_successes"]["fraction"] == 1.0
            for m in ("depthsplat", "mvsplat", "f4splat")
        )
        and all(acid["models"][m]["compiled_both_scales_scene_successes"]["pass"] == 94 for m in ("depthsplat", "mvsplat", "f4splat"))
        and all(acid["models"][m]["native_identity_exact_scenes"]["pass"] == 94 for m in ("depthsplat", "mvsplat", "f4splat"))
        and acid_sens["models"]["depthsplat"]["below_rgb_threshold"]["cov_rel_l2_after_undo"]["min"] > 0.15
        and acid_sens["models"]["mvsplat"]["below_rgb_threshold"]["depth_rel_l2_after_undo"]["min"] > 0.08
        and acid_sens["models"]["mvsplat"]["below_rgb_threshold"]["cov_rel_l2_after_undo"]["min"] > 0.15,
        {
            "aggregate": acid["aggregate"],
            "DepthSplat": {
                "raw_case_failures": acid["models"]["depthsplat"]["raw_case_failures"],
                "compiled_case_successes": acid["models"]["depthsplat"]["compiled_case_successes"],
                "acceptance_pass": acid["models"]["depthsplat"]["acceptance_pass"],
                "subthreshold_geometry": acid_sens["models"]["depthsplat"]["below_rgb_threshold"],
            },
            "MVSplat": {
                "raw_case_failures": acid["models"]["mvsplat"]["raw_case_failures"],
                "compiled_case_successes": acid["models"]["mvsplat"]["compiled_case_successes"],
                "acceptance_pass": acid["models"]["mvsplat"]["acceptance_pass"],
                "subthreshold_geometry": acid_sens["models"]["mvsplat"]["below_rgb_threshold"],
            },
            "F4Splat": {
                "raw_case_failures": acid["models"]["f4splat"]["raw_case_failures"],
                "compiled_case_successes": acid["models"]["f4splat"]["compiled_case_successes"],
                "acceptance_pass": acid["models"]["f4splat"]["acceptance_pass"],
            },
        },
        ["results/acid_94scene_summary.json", "results/acid_visual_geometric_sensitivity.json"],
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

    robustness_files = [
        R / "f4splat_contract_robustness_scene0.json",
        R / "f4splat_contract_robustness_scene1.json",
    ]
    robustness = [load(path) for path in robustness_files]
    wrong_names = ("missing_scale", "scale_L0", "scale_L2", "scale_L1_on_means_port")
    expected_acceptance = {
        "correct": True,
        "missing_scale": False,
        "scale_L0": False,
        "scale_L2": False,
        "scale_L1_on_means_port": False,
    }
    check(
        "Independent physical boundary laws reject missing/wrong semantic contracts on two real F4Splat scenes even when typed re-audit self-closes",
        all(x["all_decisions_correct"] for x in robustness)
        and all(x["observed_acceptance"] == expected_acceptance for x in robustness)
        and all(x["variants"]["correct"]["repaired"]["failed_typed_ports"] == 0 for x in robustness)
        and all(x["variants"]["correct"]["certificate"]["accepted"] for x in robustness)
        and all(
            x["variants"][name]["repaired"]["failed_typed_ports"] == 0
            for x in robustness for name in wrong_names
        )
        and all(
            not x["variants"][name]["certificate"]["accepted"]
            for x in robustness for name in wrong_names
        )
        and all(
            "boundary_law_failed:rendered_RGB_L0" in x["variants"][name]["certificate"]["rejection_reasons"]
            for x in robustness for name in wrong_names
        ),
        {
            "observed_acceptance": [x["observed_acceptance"] for x in robustness],
            "typed_closure": [
                {
                    name: x["variants"][name]["repaired"]["failed_typed_ports"] == 0
                    for name in ("correct", *wrong_names)
                }
                for x in robustness
            ],
            "rgb_mae": [
                {name: x["variants"][name]["boundary"]["rgb_mae"] for name in ("correct", *wrong_names)}
                for x in robustness
            ],
        },
        ["results/f4splat_contract_robustness_scene0.json", "results/f4splat_contract_robustness_scene1.json"],
        checks,
    )

    contract_specs = load(R / "contract_spec_summary.json")
    check(
        "Declarative contract specs store physical relations/semantic ports rather than compiled repair factors and resolve dynamic model-dependent slices",
        contract_specs["all_pass"]
        and contract_specs["specs_store_no_explicit_compiled_exponents_or_factors"]
        and contract_specs["dynamic_mvsplat_resolution"]["moves_with_model_attributes"]
        and contract_specs["compiled_plan_counts"] == {
            "DepthSplat": 6,
            "MVSplat": 3,
            "F4Splat_repair_group_only": 1,
            "InstantNuRec_explicit_carrier": 1,
        }
        and all(x["exact_identity_by_construction"] for x in contract_specs["native_identity_certificates"].values()),
        {
            "spec_files": contract_specs["spec_files"],
            "forbidden_factor_keys": contract_specs["forbidden_compiled_factor_keys"],
            "dynamic_mvsplat_resolution": contract_specs["dynamic_mvsplat_resolution"],
            "compiled_plan_counts": contract_specs["compiled_plan_counts"],
        },
        "results/contract_spec_summary.json",
        checks,
    )

    annotation_burden = load(R / "annotation_burden_summary.json")
    check(
        "Declarative adapters contain no hand-coded compiled factors and explicitly quantify the remaining semantic annotation burden",
        annotation_burden["all_pass"]
        and annotation_burden["totals"]["anchors"] == 4
        and annotation_burden["totals"]["symbolic_constraints"] == 13
        and annotation_burden["totals"]["semantic_type_attachments"] == 12
        and annotation_burden["totals"]["typed_scalar_attribute_attachments"] == 1
        and annotation_burden["totals"]["derived_physical_types"] == 19
        and annotation_burden["totals"]["explicit_compiled_factor_fields"] == 0
        and annotation_burden["location_hypothesis_evidence"]["architectures_with_executable_location_search"] == 3
        and annotation_burden["location_hypothesis_evidence"]["prospective_multiscene_replication_searches"] == 12
        and annotation_burden["location_hypothesis_evidence"]["prospective_multiscene_correct_unique_selections"] == 12
        and annotation_burden["location_hypothesis_evidence"]["wrong_candidates_accepted"] == 0
        and annotation_burden["location_hypothesis_evidence"]["all_candidates_native_exact"]
        and not annotation_burden["location_hypothesis_evidence"]["candidate_generation_automatic"]
        and annotation_burden["location_hypothesis_evidence"]["candidate_evaluation_and_unique_selection_automatic"]
        and annotation_burden["closure_hypothesis_evidence"]["architectures_with_executable_closure_search"] == 2
        and annotation_burden["closure_hypothesis_evidence"]["initial_real_checkpoint_studies_pass"]
        and annotation_burden["closure_hypothesis_evidence"]["prospective_multiscene_replication_searches"] == 8
        and annotation_burden["closure_hypothesis_evidence"]["prospective_multiscene_correct_closure_recoveries"] == 8
        and annotation_burden["closure_hypothesis_evidence"]["improper_candidates_accepted"] == 0
        and annotation_burden["closure_hypothesis_evidence"]["all_candidates_native_exact"]
        and not annotation_burden["closure_hypothesis_evidence"]["candidate_grouping_generation_automatic"]
        and annotation_burden["closure_hypothesis_evidence"]["subset_enumeration_automatic"]
        and annotation_burden["closure_hypothesis_evidence"]["certificate_evaluation_and_minimal_selection_automatic"]
        and annotation_burden["closure_hypothesis_evidence"]["ambiguity_fails_closed"]
        and annotation_burden["joint_contract_synthesis_evidence"]["joint_hypotheses"] == 25
        and annotation_burden["joint_contract_synthesis_evidence"]["unique_selected_contract"] == "scales|L^1"
        and annotation_burden["joint_contract_synthesis_evidence"]["wrong_hypotheses_accepted"] == 0
        and annotation_burden["joint_contract_synthesis_evidence"]["candidate_generator_isolated"]
        and not annotation_burden["joint_contract_synthesis_evidence"]["reads_expected_target"]
        and annotation_burden["joint_contract_synthesis_evidence"]["architectures_with_joint_synthesis"] == 3
        and len(annotation_burden["joint_contract_synthesis_evidence"]["interface_forms"]) == 3
        and annotation_burden["joint_contract_synthesis_evidence"]["prospective_replication_scene_searches"] == 12
        and annotation_burden["joint_contract_synthesis_evidence"]["prospective_replication_successes"] == 12
        and annotation_burden["joint_contract_synthesis_evidence"]["prospective_replication_hypotheses"] == 280
        and annotation_burden["joint_contract_synthesis_evidence"]["mvsplat_paired_residual_scene_searches"] == 4
        and annotation_burden["joint_contract_synthesis_evidence"]["mvsplat_paired_residual_successes"] == 4
        and annotation_burden["joint_contract_synthesis_evidence"]["mvsplat_paired_residual_hypotheses"] == 120
        and annotation_burden["joint_contract_synthesis_evidence"]["mvsplat_typed_closed_wrong_interface_rejections"] == 4
        and annotation_burden["joint_contract_synthesis_evidence"]["depthsplat_development_joint_hypotheses"] == 15
        and annotation_burden["joint_contract_synthesis_evidence"]["depthsplat_unique_selected_contract"] == "ch3|L^1"
        and annotation_burden["joint_contract_synthesis_evidence"]["depthsplat_raw_empirical_exponent_mismatch_scenes"] == 4
        and annotation_burden["joint_contract_synthesis_evidence"]["all_prospective_candidates_native_exact"]
        and annotation_burden["joint_contract_synthesis_evidence"]["all_prospective_runners_answer_free"]
        and annotation_burden["trace_bracket_cegis_evidence"]["prospective_search_heldout_runs"] == annotation_burden["trace_bracket_cegis_evidence"]["closed_runs"] == 8
        and annotation_burden["trace_bracket_cegis_evidence"]["starts_from_zero_learned_contracts"]
        and not annotation_burden["trace_bracket_cegis_evidence"]["reads_repair_group_fields"]
        and not annotation_burden["trace_bracket_cegis_evidence"]["reads_expected_closure"]
        and not annotation_burden["trace_bracket_cegis_evidence"]["enumerates_all_subsets"]
        and annotation_burden["trace_bracket_cegis_evidence"]["all_native_exact"]
        and annotation_burden["trace_bracket_cegis_evidence"]["all_typed_closed"]
        and annotation_burden["trace_bracket_cegis_evidence"]["all_boundary_checks_pass"]
        and not annotation_burden["automation_boundary"]["zero_annotation_claim_supported"],
        {
            "totals": annotation_burden["totals"],
            "location_hypothesis_evidence": annotation_burden["location_hypothesis_evidence"],
            "closure_hypothesis_evidence": annotation_burden["closure_hypothesis_evidence"],
            "joint_contract_synthesis_evidence": annotation_burden["joint_contract_synthesis_evidence"],
            "trace_bracket_cegis_evidence": annotation_burden["trace_bracket_cegis_evidence"],
            "still_manual": annotation_burden["automation_boundary"]["still_manual"],
            "zero_annotation_claim_supported": annotation_burden["automation_boundary"]["zero_annotation_claim_supported"],
        },
        "results/annotation_burden_summary.json",
        checks,
    )

    physical_types = load(R / "physical_type_constraint_summary.json")
    check(
        "Executable physical constraints derive all live DepthSplat/MVSplat/F4Splat/Instant-NuRec L^k contract exponents and fail closed on unresolved or contradictory systems",
        physical_types["all_pass"]
        and physical_types["all_live_contracts_match"]
        and physical_types["fail_closed_controls"]["unanchored_component_consistent_but_unresolved"]
        and physical_types["fail_closed_controls"]["contradictory_type_system_rejected"]
        and physical_types["derived_exponents"]["DepthSplat"]["inverse_depth_residual"] == -1
        and physical_types["derived_exponents"]["DepthSplat"]["gaussian_covariance"] == 2
        and physical_types["derived_exponents"]["MVSplat"]["delta_disparity"] == -1
        and physical_types["derived_exponents"]["F4Splat"]["gaussian_scale"] == 1
        and physical_types["derived_exponents"]["InstantNuRec"]["inverse_world_length"] == -1
        and physical_types["live_contracts_match_derived_exponents"]["InstantNuRec"]["scene_rescale"],
        physical_types,
        "results/physical_type_constraint_summary.json",
        checks,
    )

    f4_hypotheses = [
        load(R / "f4splat_contract_hypothesis_search_scene0.json"),
        load(R / "f4splat_contract_hypothesis_search_scene1.json"),
    ]
    mv_hypotheses = [
        load(R / "mvsplat_contract_hypothesis_search_scene0_2v.json"),
        load(R / "mvsplat_contract_hypothesis_search_scene1_2v.json"),
    ]
    check(
        "Executable contract hypotheses uniquely recover F4Splat Gaussian scale L1 and MVSplat learned disparity-refiner L-1 on two real scenes each",
        all(x["selection"]["unique"] and x["selection"]["selected_label"] == "L^1" and x["recovered_expected_type"] for x in f4_hypotheses)
        and all(x["selection"]["unique"] and x["selection"]["selected_label"] == "L^-1" and x["recovered_expected_type"] for x in mv_hypotheses)
        and all(x["selection"]["accepted_labels"] == ["L^1"] for x in f4_hypotheses)
        and all(x["selection"]["accepted_labels"] == ["L^-1"] for x in mv_hypotheses),
        {
            "F4Splat": [x["selection"] for x in f4_hypotheses],
            "MVSplat": [x["selection"] for x in mv_hypotheses],
        },
        [
            "results/f4splat_contract_hypothesis_search_scene0.json",
            "results/f4splat_contract_hypothesis_search_scene1.json",
            "results/mvsplat_contract_hypothesis_search_scene0_2v.json",
            "results/mvsplat_contract_hypothesis_search_scene1_2v.json",
        ],
        checks,
    )

    mvs_port = load(R / "mvsplat_port_location_heldout.json")
    check(
        "Held-out MVSplat sibling-channel hypotheses uniquely recover the coarse-disparity refiner input while holding L-1 fixed",
        mvs_port["recovered_expected_port"]
        and mvs_port["selection"]["unique"]
        and mvs_port["selection"]["accepted_labels"] == ["coarse_disparity"]
        and mvs_port["selection"]["selected_label"] == "coarse_disparity"
        and set(mvs_port["candidates"]) == {"last_proj_feature", "coarse_disparity", "pdf_max_confidence"}
        and all(all(v == 0.0 for v in c["native_identity"].values()) for c in mvs_port["candidates"].values())
        and mvs_port["candidates"]["coarse_disparity"]["typed_reaudit"]["failed_typed_ports"] == 0
        and mvs_port["candidates"]["coarse_disparity"]["certificate"]["accepted"]
        and not mvs_port["candidates"]["last_proj_feature"]["certificate"]["accepted"]
        and not mvs_port["candidates"]["pdf_max_confidence"]["certificate"]["accepted"]
        and max(x["rgb_mae"] for x in mvs_port["candidates"]["coarse_disparity"]["boundary"].values()) < 0.005,
        {
            "scene": mvs_port["metadata"]["scene"],
            "chunk": mvs_port["metadata"]["chunk"],
            "scales": mvs_port["metadata"]["scales"],
            "selection": mvs_port["selection"],
            "candidates": {
                name: {
                    "slice": row["input_slice"],
                    "failed_typed_ports": row["typed_reaudit"]["failed_typed_ports"],
                    "accepted": row["certificate"]["accepted"],
                    "rgb_mae": {s: x["rgb_mae"] for s, x in row["boundary"].items()},
                }
                for name, row in mvs_port["candidates"].items()
            },
        },
        "results/mvsplat_port_location_heldout.json",
        checks,
    )

    ds_port = load(R / "depthsplat_port_location_heldout.json")
    check(
        "Held-out DepthSplat sibling-channel hypotheses uniquely recover the metric-depth gaussian-regressor input while holding L1 fixed",
        ds_port["metadata"]["preregistration_sha256"] == "f96deaa176b6729983a90e04eec063369534996136b41dbafbd89fe0eb09ff78"
        and ds_port["selection"]["unique"]
        and ds_port["selection"]["accepted_labels"] == ["metric_depth"]
        and ds_port["selection"]["selected_label"] == "metric_depth"
        and ds_port["recovered_expected_port"]
        and ds_port["metadata"]["acceptance_boundary"]["geometry_used_for_acceptance"] is False
        and all(all(float(v) == 0.0 for v in row["native_identity"].values()) for row in ds_port["candidates"].values())
        and ds_port["candidates"]["metric_depth"]["typed_reaudit"]["failed_typed_ports"] == 0
        and ds_port["candidates"]["metric_depth"]["certificate"]["accepted"]
        and not ds_port["candidates"]["rgb_blue"]["certificate"]["accepted"]
        and not ds_port["candidates"]["match_probability"]["certificate"]["accepted"]
        and max(x["rgb_mae"] for x in ds_port["candidates"]["metric_depth"]["boundary"].values()) < 0.002,
        {
            "scene": ds_port["metadata"]["scene"],
            "selection": ds_port["selection"],
            "candidate_slices": {k: v["input_slice"] for k, v in ds_port["candidates"].items()},
            "candidate_rgb_max": {k: max(x["rgb_mae"] for x in v["boundary"].values()) for k, v in ds_port["candidates"].items()},
        },
        "results/depthsplat_port_location_heldout.json",
        checks,
    )

    f4_port = load(R / "f4splat_port_hypothesis_heldout.json")
    check(
        "Held-out executable port hypotheses uniquely recover the F4Splat Gaussian-scale sibling output while holding L1 fixed",
        f4_port["metadata"]["semantic_exponent_shared_by_all_candidates"] == 1
        and f4_port["selection"]["unique"]
        and f4_port["selection"]["accepted_labels"] == ["scales"]
        and f4_port["selection"]["selected_label"] == "scales"
        and f4_port["recovered_correct_port"]
        and not f4_port["candidates"]["means"]["certificate"]["accepted"]
        and f4_port["candidates"]["means"]["repaired"]["failed_typed_ports"] == 0
        and f4_port["candidates"]["scales"]["certificate"]["accepted"]
        and f4_port["candidates"]["scales"]["repaired"]["failed_typed_ports"] == 0
        and max(f4_port["candidates"]["scales"]["boundary"]["rgb_mae"].values()) < 1e-5,
        {
            "scene": f4_port["metadata"]["scene"],
            "scales": f4_port["metadata"]["scales"],
            "selection": f4_port["selection"],
            "means_candidate_rgb_mae": f4_port["candidates"]["means"]["boundary"]["rgb_mae"],
            "scales_candidate_rgb_mae": f4_port["candidates"]["scales"]["boundary"]["rgb_mae"],
        },
        "results/f4splat_port_hypothesis_heldout.json",
        checks,
    )

    port_rep = load(R / "port_location_multiscene_summary.json")
    check(
        "Prospectively frozen semantic-port location replication recovers the expected unique location on 12/12 new scenes across three architectures",
        port_rep["all_pass"]
        and port_rep["metadata"]["preregistration_sha256"] == "038a26337b489fec3b3cbc68dc0f8c6772e90bd2a94a636b57c9187edc067202"
        and port_rep["metadata"]["distinct_physical_scenes"] == 12
        and port_rep["aggregate"] == {
            "scene_searches": 12,
            "correct_unique_selections": 12,
            "wrong_candidates_accepted": 0,
            "all_candidates_native_exact": True,
        }
        and all(port_rep["models"][m]["scene_searches"] == 4 for m in ("depthsplat", "mvsplat", "f4splat"))
        and all(port_rep["models"][m]["correct_unique_selections"] == 4 for m in ("depthsplat", "mvsplat", "f4splat"))
        and all(port_rep["models"][m]["all_candidates_native_exact"] for m in ("depthsplat", "mvsplat", "f4splat"))
        and port_rep["models"]["depthsplat"]["correct_candidate_rgb_mae"]["max"] < 0.002
        and port_rep["models"]["mvsplat"]["correct_candidate_rgb_mae"]["max"] < 0.005
        and port_rep["models"]["f4splat"]["correct_candidate_rgb_mae"]["max"] < 1e-5,
        {
            "aggregate": port_rep["aggregate"],
            "per_model": {
                m: {
                    "scene_searches": port_rep["models"][m]["scene_searches"],
                    "correct_unique_selections": port_rep["models"][m]["correct_unique_selections"],
                    "correct_candidate_rgb_mae": port_rep["models"][m]["correct_candidate_rgb_mae"],
                }
                for m in ("depthsplat", "mvsplat", "f4splat")
            },
        },
        "results/port_location_multiscene_summary.json",
        checks,
    )

    group_single = load(R / "repair_group_hypothesis_summary.json")
    check(
        "Executable closure-set hypotheses uniquely recover complete learned repair closures on real MVSplat and DepthSplat scenes",
        group_single["all_pass"]
        and group_single["metadata"]["preregistration_sha256"] == "6bdbbac48fac528813862bcad1a82828ed39429af7246010b35572a9bb286d89"
        and all(group_single["checks"].values())
        and group_single["mvsplat"]["selection"] == {"accepted_labels": ["both"], "unique": True, "selected_label": "both"}
        and group_single["mvsplat"]["closure_selection"]["unique_minimal"]
        and group_single["depthsplat"]["closure_selection"]["unique_minimal"]
        and len(group_single["depthsplat"]["accepted_group_subsets"]) == 1,
        {
            "MVSplat": {
                "selection": group_single["mvsplat"]["selection"],
                "closure_selection": group_single["mvsplat"]["closure_selection"],
                "candidate_maxima": group_single["mvsplat"]["candidate_maxima"],
            },
            "DepthSplat": {
                "accepted_group_subsets": group_single["depthsplat"]["accepted_group_subsets"],
                "closure_selection": group_single["depthsplat"]["closure_selection"],
                "candidate_maxima": group_single["depthsplat"]["candidate_maxima"],
            },
        },
        "results/repair_group_hypothesis_summary.json",
        checks,
    )

    group_rep = load(R / "repair_group_multiscene_summary.json")
    check(
        "Prospectively frozen closure-set replication recovers the preregistered complete closure on 8/8 new scenes",
        group_rep["all_pass"]
        and group_rep["metadata"]["preregistration_sha256"] == "a2607b6566882d492cd962c13bea2cff54844fd88c90a65a8d15b6927ee9ae40"
        and group_rep["metadata"]["distinct_physical_scenes"] == 8
        and group_rep["aggregate"] == {
            "scene_searches": 8,
            "correct_closure_recoveries": 8,
            "improper_candidates_accepted": 0,
            "all_candidates_native_exact": True,
        }
        and group_rep["models"]["depthsplat"]["scene_searches"] == 4
        and group_rep["models"]["depthsplat"]["correct_closure_recoveries"] == 4
        and group_rep["models"]["mvsplat"]["scene_searches"] == 4
        and group_rep["models"]["mvsplat"]["correct_closure_recoveries"] == 4,
        {
            "aggregate": group_rep["aggregate"],
            "DepthSplat": group_rep["models"]["depthsplat"],
            "MVSplat": group_rep["models"]["mvsplat"],
        },
        "results/repair_group_multiscene_summary.json",
        checks,
    )

    native_quality = load(R / "native_quality_21scene_summary.json")
    check(
        "Standard 21-scene native NVS quality is exactly preserved across 4032 paired raw/compiler target renders",
        native_quality["all_pass"]
        and native_quality["metadata"]["preregistration_sha256"] == "ed1e428afae3b29cabf55497dbb903120f4b585d7370feda68aa53cb17cd8914"
        and native_quality["metadata"]["independent_physical_scenes"] == 21
        and native_quality["metadata"]["non_context_targets_per_scene"] == 48
        and not native_quality["metadata"]["lpips_in_gate"]
        and native_quality["aggregate"] == {
            "model_scene_pairs": 42,
            "non_context_target_images_per_mode": 2016,
            "paired_raw_plus_compiled_target_renders": 4032,
        }
        and all(native_quality["models"][m]["non_context_target_images"] == 1008 for m in ("depthsplat", "mvsplat"))
        and all(native_quality["models"][m]["scene_level_model_native_exact"] == {"pass": 21, "total": 21} for m in ("depthsplat", "mvsplat"))
        and all(native_quality["models"][m]["scene_level_render_native_exact"] == {"pass": 21, "total": 21} for m in ("depthsplat", "mvsplat"))
        and all(native_quality["models"][m]["render_max_abs_raw_vs_compiled"] == 0.0 for m in ("depthsplat", "mvsplat"))
        and all(native_quality["models"][m]["quality_identity"]["psnr_all_target_values_exact"] for m in ("depthsplat", "mvsplat"))
        and all(native_quality["models"][m]["quality_identity"]["ssim_all_target_values_exact"] for m in ("depthsplat", "mvsplat"))
        and all(native_quality["models"][m]["quality_identity"]["max_abs_psnr_difference"] == 0.0 for m in ("depthsplat", "mvsplat"))
        and all(native_quality["models"][m]["quality_identity"]["max_abs_ssim_difference"] == 0.0 for m in ("depthsplat", "mvsplat")),
        {
            "aggregate": native_quality["aggregate"],
            "DepthSplat": native_quality["models"]["depthsplat"],
            "MVSplat": native_quality["models"]["mvsplat"],
            "LPIPS_in_gate": native_quality["metadata"]["lpips_in_gate"],
            "LPIPS_reason": native_quality["metadata"]["lpips_reason"],
        },
        "results/native_quality_21scene_summary.json",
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

    abi_ext = load(R / "unit_abi_extension_summary.json")
    scan = abi_ext["untyped_interface_scan"]
    f4_auto = abi_ext["f4_untyped_output_candidate_generation"]
    check(
        "Runtime unit-orbit candidate generation succeeds on 12/12 blind replications across three architectures without reading the target semantic location during candidate generation",
        abi_ext["checks"]["automatic_candidate_generation_12_of_12"]
        and scan["depthsplat"]["rank1_successes"] == scan["depthsplat"]["scene_searches"] == 4
        and scan["mvsplat"]["rank1_successes"] == scan["mvsplat"]["scene_searches"] == 4
        and f4_auto["replication"]["passes"] == f4_auto["replication"]["scene_searches"] == 4
        and f4_auto["replication"]["all_unique_scales"]
        and all(not row["uses_contract_specs"] and not row["uses_known_semantic_port_locations"] for m in scan.values() for row in m["rows"])
        and f4_auto["replication"]["all_generation_isolated"]
        and all(row["candidate_generation_isolated_subprocess"] and not row["candidate_generation_imports_unitrepair_contracts"] and not row["candidate_generation_reads_expected_candidate_set"] and not row["candidate_generation_reads_known_output_path"] for row in f4_auto["replication"]["rows"]),
        {
            "DepthSplat": {"successes": scan["depthsplat"]["rank1_successes"], "total": scan["depthsplat"]["scene_searches"], "form": "input channel"},
            "MVSplat": {"successes": scan["mvsplat"]["rank1_successes"], "total": scan["mvsplat"]["scene_searches"], "form": "input channel"},
            "F4Splat": {"successes": f4_auto["replication"]["passes"], "total": f4_auto["replication"]["scene_searches"], "form": "output attribute", "generated_set": f4_auto["replication"]["rows"][0]["generated_candidate_attributes"], "selected": "scales"},
            "scope": f4_auto["scope"],
        },
        ["results/untyped_interface_scan_*_blind*.json", "results/f4splat_untyped_output_replication_*.json"],
        checks,
    )

    abi = abi_ext["internal_unit_abi"]
    check(
        "Internal centimeter/meter ABI faults are not rescued by the frozen global-scale grid; local linking is exact for DepthSplat and materially better but misses the strict 1e-5 MVSplat gate",
        abi_ext["checks"]["depthsplat_cm_local_link_exact"]
        and abi_ext["checks"]["mvsplat_cm_strict_gate_preserved_negative"]
        and abi_ext["checks"]["mvsplat_cm_local_link_materially_beats_global_grid"]
        and abi["depthsplat"]["best_global_max_metric"] > 1.0
        and abi["depthsplat"]["centimeter_local_max_metric"] == 0.0
        and abi["mvsplat"]["best_global_max_metric"] > 0.5
        and 0.0 < abi["mvsplat"]["centimeter_local_max_metric"] < 0.01,
        {
            "DepthSplat": abi["depthsplat"],
            "MVSplat": abi["mvsplat"],
            "important_negative": "MVSplat centimeter/meter local link does not satisfy the frozen 1e-5 gate",
        },
        ["results/internal_unit_abi_fault_depthsplat.json", "results/internal_unit_abi_fault_mvsplat.json"],
        checks,
    )

    check(
        "Power-of-two internal ABI diagnostic restores both real checkpoints exactly, isolating the MVSplat centimeter residual to floating-point unit round-trip amplification",
        abi_ext["checks"]["binary_exact_control_both_exact"]
        and abi["depthsplat"]["binary_exact"]
        and abi["mvsplat"]["binary_exact"],
        {m: abi[m]["binary_exact_local_metrics"] for m in ("depthsplat", "mvsplat")},
        ["results/internal_unit_abi_binary_control_depthsplat.json", "results/internal_unit_abi_binary_control_mvsplat.json"],
        checks,
    )

    abi_rep = abi_ext["internal_unit_abi_multiscene_replication"]
    check(
        "Internal centimeter/meter ABI linking replicates on 8/8 additional model-scene pairs with material fault, >20x minimax recovery, bounded local error, and exact power-of-two controls",
        abi_ext["checks"]["internal_abi_multiscene_replication_8_of_8"]
        and abi_rep["depthsplat"]["passes"] == abi_rep["depthsplat"]["scene_searches"] == 4
        and abi_rep["mvsplat"]["passes"] == abi_rep["mvsplat"]["scene_searches"] == 4
        and abi_rep["depthsplat"]["local_max_range"][1] == 0.0
        and abi_rep["mvsplat"]["local_max_range"][1] < 0.02
        and abi_rep["mvsplat"]["improvement_range"][0] > 20.0
        and abi_rep["depthsplat"]["binary_exact_scenes"] == 4
        and abi_rep["mvsplat"]["binary_exact_scenes"] == 4,
        abi_rep,
        "results/internal_unit_abi_multiscene_*.json",
        checks,
    )

    # Repository-only verification must not require ignored third-party trees.
    # The committed ecosystem inventory stores the exact pinned commit, source
    # SHA256, snippet, and line anchors. When third_party is present (full
    # reproduction checkout), we additionally live-revalidate those files.
    ecosystem = load(R / "physical_convention_ecosystem_inventory.json")
    mvs_source = ecosystem["models"]["MVSplat"]
    mvs_anchors = mvs_source["source_anchors"]
    expected_mvs_anchors = {
        ("third_party/mvsplat/config/dataset/re10k.yaml", "make_baseline_1: true", "829c1608320c46be1c630cb0c323d4030f0af1772f04af42e842d49bd108b6a7"),
        ("third_party/mvsplat/config/dataset/re10k.yaml", "baseline_scale_bounds: true", "829c1608320c46be1c630cb0c323d4030f0af1772f04af42e842d49bd108b6a7"),
        ("third_party/mvsplat/config/experiment/re10k.yaml", "make_baseline_1: false", "588e67f9af4b64a9aad9e67f0212160e1bcf42468adf2d50512672a6c631ad29"),
        ("third_party/mvsplat/config/experiment/re10k.yaml", "baseline_scale_bounds: false", "588e67f9af4b64a9aad9e67f0212160e1bcf42468adf2d50512672a6c631ad29"),
    }
    observed_mvs_anchors = {
        (a["path"], a["required_snippet"], a["sha256"])
        for a in mvs_anchors if a["present"]
    }
    mvs_inventory_ok = (
        mvs_source["expected_commit"] == "01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01"
        and mvs_source["commit_matches"]
        and mvs_source["all_source_anchors_present"]
        and expected_mvs_anchors <= observed_mvs_anchors
    )
    mvs_live_ok = all(live_source_anchor_matches(a) for a in mvs_anchors)
    mvs_live_available = all((ROOT / a["path"]).exists() for a in mvs_anchors)

    natural_cfg = load(R / "mvsplat_re10k_default_preprocessor_abi_summary.json")
    natural_outcome = natural_cfg["mixed_confirmatory_outcome"]
    natural_cont = natural_cfg["continuous_mapping"]
    check(
        "Pinned MVSplat repository defaults expose a real preprocessing/checkpoint convention compatibility surface: UnitRepair restores 2/2 released-checkpoint mappings while the preregistered raw material-change gate remains mixed at 1/2 and no monotonic GT-quality improvement is claimed",
        natural_cfg["all_integrity_checks_pass"]
        and mvs_inventory_ok
        and mvs_live_ok
        and natural_outcome["unit_ratio_matches_baseline"] == natural_outcome["compiled_mapping_recovery"] == natural_outcome["total"] == 2
        and natural_outcome["repo_default_material_raw_rgb"] == 1
        and natural_outcome["raw_material_gate_is_not_universal"]
        and max(natural_cont["compiled_rgb_mae"]) < 5e-5
        and natural_cont["raw_to_compiled_geometry_improvement"][0] > 100.0
        and natural_cont["raw_to_compiled_geometry_improvement"][1] > 20.0
        and not natural_cfg["gt_quality"]["monotonic_quality_improvement_claim_supported"],
        {
            "upstream_default": {"make_baseline_1": True, "baseline_scale_bounds": True},
            "released_experiment_override": {"make_baseline_1": False, "baseline_scale_bounds": False},
            "source_validation": {
                "committed_inventory_exact": mvs_inventory_ok,
                "live_third_party_available": mvs_live_available,
                "live_third_party_matches_inventory": mvs_live_ok,
            },
            "outcome": natural_outcome,
            "continuous_mapping": natural_cont,
            "gt_quality": natural_cfg["gt_quality"],
            "claim_boundary": natural_cfg["metadata"]["claim_boundary"],
        },
        [
            "results/physical_convention_ecosystem_inventory.json",
            "third_party/mvsplat/config/dataset/re10k.yaml (live-revalidated when available)",
            "third_party/mvsplat/config/experiment/re10k.yaml (live-revalidated when available)",
            "results/mvsplat_re10k_default_preprocessor_abi_scene0.json",
            "results/mvsplat_re10k_default_preprocessor_abi_scene1.json",
            "results/mvsplat_re10k_default_preprocessor_abi_summary.json",
        ],
        checks,
    )

    eco_agg = ecosystem["aggregate"]
    check(
        "All six pre-existing pinned reconstruction repositories expose source-level numerical world-scale conventions, with dynamic unit evidence available for five and PF3Plat kept explicitly static-only",
        ecosystem["all_pass"]
        and eco_agg["repositories"] == eco_agg["repositories_with_source_convention_anchor"] == 6
        and eco_agg["repositories_with_dynamic_unit_evidence_in_current_project"] == 5
        and eco_agg["static_only_repositories"] == ["PF3Plat"]
        and eco_agg["all_pinned_commits_match"]
        and eco_agg["all_required_source_anchors_present"]
        and all(v["commit_matches"] and v["all_source_anchors_present"] for v in ecosystem["models"].values()),
        {
            "aggregate": eco_agg,
            "categories": {k: v["category"] for k, v in ecosystem["models"].items()},
            "dynamic_evidence": {k: v["dynamic_evidence_available"] for k, v in ecosystem["models"].items()},
            "claim_boundary": ecosystem["metadata"]["claim_boundary"],
        },
        "results/physical_convention_ecosystem_inventory.json",
        checks,
    )

    joint = load(R / "f4splat_joint_contract_synthesis.json")
    joint_selected = joint["selection"]
    joint_correct = joint["candidates"]["scales|L^1"]
    check(
        "Process-isolated F4Splat joint contract synthesis uniquely recovers both the physical output location and L^1 exponent from 25 frozen location-by-type hypotheses",
        joint["candidate_count"] == 25
        and joint["generated_reliable_attributes"] == ["harmonics", "means", "opacities", "rotations", "scales"]
        and joint["candidate_exponents"] == [-2, -1, 0, 1, 2]
        and joint_selected["unique"]
        and joint_selected["accepted_labels"] == ["scales|L^1"]
        and joint_selected["selected_label"] == "scales|L^1"
        and joint["metadata"]["candidate_generator_isolated"]
        and not joint["metadata"]["candidate_generator_imports_unitrepair_contracts"]
        and not joint["metadata"]["candidate_generator_reads_expected_candidate_set"]
        and not joint["metadata"]["expected_target_visible_to_runner"]
        and joint["metadata"]["evaluator_loaded_forbidden_semantic_modules"] == []
        and joint_correct["certificate"]["accepted"]
        and joint_correct["certificate"]["native_identity"]
        and joint_correct["certificate"]["typed_closure"]
        and all(x["passed"] for x in joint_correct["certificate"]["boundary_checks"])
        and all(not row["certificate"]["accepted"] for label, row in joint["candidates"].items() if label != "scales|L^1"),
        {
            "generated_attributes": joint["generated_reliable_attributes"],
            "candidate_exponents": joint["candidate_exponents"],
            "candidate_count": joint["candidate_count"],
            "selection": joint_selected,
            "correct_candidate_boundary": joint_correct["boundary"],
            "claim_boundary": joint["metadata"]["claim_boundary"],
        },
        [
            "experiments/f4splat_joint_contract_synthesis_protocol.json",
            "experiments/f4splat_joint_contract_synthesis.py",
            "results/f4splat_joint_contract_synthesis.json",
        ],
        checks,
    )

    dose = load(R / "mvsplat_re10k_default_preprocessor_dose_summary.json")
    dose_checks = dose["checks"]
    check(
        "Real MVSplat repository-default preprocessing exhibits a preregistered within-sequence dose-response across 36 context pairs while UnitRepair restores every mapping and the overly strict outer-adapter 1e-5 gate remains a preserved negative",
        dose["status"] == "MIXED"
        and dose["metadata"]["pairs"] == 36
        and dose["metadata"]["independent_sequences"] == 2
        and dose["groups"]["far"]["pairs"] == dose["groups"]["far"]["raw_material_rgb"] == 23
        and dose["groups"]["far"]["raw_material_fraction"] == 1.0
        and dose["groups"]["near"]["pairs"] == dose["groups"]["near"]["raw_nonmaterial_rgb"] == 4
        and dose["groups"]["near"]["raw_nonmaterial_fraction"] == 1.0
        and dose["dose_response"]["spearman_abs_log_baseline_vs_raw_geometry_max"] > 0.8
        and dose["dose_response"]["spearman_abs_log_baseline_vs_raw_rgb_mae"] > 0.9
        and dose["groups"]["far"]["geometry_improvement"]["median"] > 900.0
        and dose["mapping_metrics"]["compiled_rgb_mae"]["max"] < 1e-4
        and dose["mapping_metrics"]["compiled_geometry_max_rel_l2"]["max"] < 0.005
        and dose["gt_quality_deltas"]["raw_psnr_delta_db"]["min"] < -4.0
        and max(abs(dose["gt_quality_deltas"]["compiled_psnr_delta_db"][k]) for k in ("min", "max")) < 0.002
        and dose_checks["all_36_pairs_present"]
        and dose_checks["far_raw_material_fraction"]
        and dose_checks["near_raw_nonmaterial_fraction"]
        and dose_checks["baseline_deviation_predicts_raw_geometry"]
        and dose_checks["far_median_geometry_improvement"]
        and dose_checks["compiled_rgb_all_below_gate"]
        and dose_checks["compiled_geometry_all_below_gate"]
        and not dose_checks["outer_adapter_all_below_gate"]
        and not dose_checks["all_recovery_checks_pass"]
        and dose["mapping_metrics"]["outer_adapter_rgb_mae"]["max"] > 1e-5,
        {
            "status": dose["status"],
            "independent_sequences": dose["metadata"]["independent_sequences"],
            "far": dose["groups"]["far"],
            "near": dose["groups"]["near"],
            "dose_response": dose["dose_response"],
            "mapping_metrics": dose["mapping_metrics"],
            "gt_quality_deltas": dose["gt_quality_deltas"],
            "preserved_negative": "outer_adapter_all_below_gate is false at the frozen 1e-5 RGB threshold",
            "claim_boundary": dose["metadata"]["claim_boundary"],
        },
        [
            "experiments/mvsplat_re10k_default_preprocessor_dose_protocol.json",
            "results/mvsplat_re10k_default_preprocessor_dose/*.json",
            "results/mvsplat_re10k_default_preprocessor_dose_summary.json",
        ],
        checks,
    )

    cegis = load(R / "trace_bracket_cegis_summary.json")
    cegis_agg = cegis["aggregate"]
    cegis_runner = (ROOT / "experiments" / "trace_bracket_cegis.py").read_text()
    check(
        "Prospectively frozen trace-bracket CEGIS synthesizes complete repair closures on 8/8 search-held-out DepthSplat/MVSplat scenes without repair-group labels, expected closures, or subset enumeration",
        cegis["status"] == "PASS"
        and cegis_agg["runs"] == cegis_agg["closed"] == 8
        and cegis_agg["no_repair_group_or_expected_closure_inputs"]
        and cegis_agg["all_within_iteration_budget"]
        and cegis_agg["all_native_exact"]
        and cegis_agg["all_typed_closed"]
        and cegis_agg["all_boundary_checks_pass"]
        and cegis_agg["depthsplat_iterations"] == [2, 2, 2, 2]
        and cegis_agg["mvsplat_iterations"] == [1, 1, 1, 1]
        and cegis["metadata"]["no_expected_closure_used_for_acceptance"]
        and ".repair_group" not in cegis_runner
        and "enumerate_group_subsets" not in cegis_runner
        and all(not row["reads_repair_group_fields"] and not row["reads_expected_closure"] and not row["enumerates_all_subsets"] for row in cegis["rows"])
        and all(row["closed"] and row["final_certificate"]["accepted"] for row in cegis["rows"]),
        {
            "aggregate": cegis_agg,
            "scenes": [{"model": row["model"], "scene": row["scene"], "chunk": row["chunk"], "iterations": row["iterations"]} for row in cegis["rows"]],
            "claim_boundary": cegis["metadata"]["claim_boundary"],
        },
        [
            "experiments/trace_bracket_cegis_protocol.json",
            "src/trace_bracket.py",
            "results/trace_bracket_cegis/*.json",
            "results/trace_bracket_cegis_summary.json",
        ],
        checks,
    )

    joint_rep = load(R / "f4splat_joint_contract_replication_summary.json")
    joint_rep_agg = joint_rep["aggregate"]
    check(
        "Prospectively frozen answer-free F4Splat joint contract synthesis replicates on 4/4 task-held-out scenes, uniquely recovering scales:L^1 from 100 total location-by-exponent hypotheses",
        joint_rep["all_pass"]
        and joint_rep_agg["scene_searches"] == joint_rep_agg["successful_replications"] == 4
        and joint_rep_agg["candidate_searches"] == 100
        and joint_rep_agg["distinct_chunks"] == 4
        and joint_rep["metadata"]["expected_selection"] == "scales|L^1"
        and joint_rep["metadata"]["expected_selection_absent_from_runner_protocol"]
        and all(row["candidate_count"] == 25 for row in joint_rep["rows"])
        and all(row["selection"]["unique"] for row in joint_rep["rows"])
        and all(row["selection"]["accepted_labels"] == ["scales|L^1"] for row in joint_rep["rows"])
        and all(row["selection"]["selected_label"] == "scales|L^1" for row in joint_rep["rows"])
        and all(row["all_candidates_native_exact"] for row in joint_rep["rows"])
        and all(row["no_semantic_answer_leakage"] for row in joint_rep["rows"])
        and all(row["full_location_by_exponent_grid"] for row in joint_rep["rows"])
        and all(row["expected_candidate_certificate_passes"] for row in joint_rep["rows"])
        and all(row["replication_success"] for row in joint_rep["rows"]),
        {
            "aggregate": joint_rep_agg,
            "selections": [row["selection"] for row in joint_rep["rows"]],
            "chunks": [row["chunk"] for row in joint_rep["rows"]],
            "answer_free": all(row["no_semantic_answer_leakage"] for row in joint_rep["rows"]),
            "claim_boundary": joint_rep["metadata"]["claim_boundary"],
        },
        [
            "experiments/f4splat_joint_contract_replication_prereg.json",
            "experiments/f4splat_joint_contract_replication_protocol.json",
            "experiments/f4splat_joint_contract_replication.py",
            "results/f4splat_joint_contract_replication/*.json",
            "results/f4splat_joint_contract_replication_summary.json",
        ],
        checks,
    )

    ds_joint_rep = load(R / "depthsplat_joint_input_replication_summary.json")
    ds_joint_agg = ds_joint_rep["aggregate"]
    check(
        "Prospectively frozen answer-free DepthSplat joint input-channel and physical-exponent synthesis replicates on 4/4 task-held-out scenes, uniquely recovering ch3:L^1 from 60 total channel-by-exponent hypotheses even though raw unit-orbit fitting predicts L^2 on all four scenes",
        ds_joint_rep["all_pass"]
        and ds_joint_agg["scene_searches"] == ds_joint_agg["successful_replications"] == 4
        and ds_joint_agg["candidate_searches"] == 60
        and ds_joint_agg["distinct_chunks"] == 4
        and ds_joint_agg["raw_empirical_exponent_differs_from_selected_semantic_exponent"] == 4
        and ds_joint_rep["metadata"]["expected_selection"] == "ch3|L^1"
        and ds_joint_rep["metadata"]["expected_selection_absent_from_execution_protocol_and_runner"]
        and all(row["generated_candidate_channels"] == [2, 3, 4] for row in ds_joint_rep["rows"])
        and all(row["candidate_count"] == 15 for row in ds_joint_rep["rows"])
        and all(row["selection"]["unique"] for row in ds_joint_rep["rows"])
        and all(row["selection"]["accepted_labels"] == ["ch3|L^1"] for row in ds_joint_rep["rows"])
        and all(row["selection"]["selected_label"] == "ch3|L^1" for row in ds_joint_rep["rows"])
        and all(row["anomaly_center_channel"] == 3 and row["anomaly_raw_best_fit_exponent"] == 2 for row in ds_joint_rep["rows"])
        and all(row["raw_empirical_exponent_differs_from_selected_semantic_exponent"] for row in ds_joint_rep["rows"])
        and all(row["all_candidates_native_exact"] for row in ds_joint_rep["rows"])
        and all(row["no_semantic_answer_leakage"] for row in ds_joint_rep["rows"])
        and all(row["full_generated_channel_by_exponent_grid"] for row in ds_joint_rep["rows"])
        and all(row["selected_certificate_passes"] and row["replication_success"] for row in ds_joint_rep["rows"]),
        {
            "aggregate": ds_joint_agg,
            "selections": [row["selection"] for row in ds_joint_rep["rows"]],
            "generated_channels": [row["generated_candidate_channels"] for row in ds_joint_rep["rows"]],
            "raw_empirical_exponents": [row["anomaly_raw_best_fit_exponent"] for row in ds_joint_rep["rows"]],
            "anomaly_gap_ratios": [row["anomaly_gap_ratio"] for row in ds_joint_rep["rows"]],
            "claim_boundary": ds_joint_rep["metadata"]["claim_boundary"],
        },
        [
            "experiments/depthsplat_joint_input_replication_prereg.json",
            "experiments/depthsplat_joint_input_replication_protocol.json",
            "experiments/depthsplat_joint_input_replication.py",
            "results/depthsplat_joint_input_replication/*.json",
            "results/depthsplat_joint_input_replication_summary.json",
        ],
        checks,
    )

    mvs_residual = load(R / "mvsplat_joint_residual_replication_summary.json")
    mvs_residual_agg = mvs_residual["aggregate"]
    expected_mvs_residual = "in:depth_predictor.refine_unet:ch35|out:depth_predictor.to_disparity:ch0|L^-1"
    check(
        "Prospectively frozen answer-free MVSplat broad-scope residual-interface synthesis replicates on 4/4 task-held-out scenes, jointly recovering learned input location, learned output location, shared L^-1 type, and atomic closure from 120 complete hypotheses while rejecting a typed-closed but physically wrong output interface on every scene",
        mvs_residual["all_pass"]
        and mvs_residual_agg["scene_searches"] == mvs_residual_agg["successful_replications"] == 4
        and mvs_residual_agg["candidate_searches"] == 120
        and mvs_residual_agg["distinct_chunks"] == 4
        and mvs_residual_agg["wrong_typed_closed_but_boundary_rejected_total"] == 4
        and mvs_residual_agg["all_answer_free"]
        and mvs_residual_agg["all_candidates_native_exact"]
        and all(row["candidate_count"] == 30 for row in mvs_residual["rows"])
        and all(row["selected_label"] == expected_mvs_residual for row in mvs_residual["rows"])
        and all(row["pass"] and all(row["checks"].values()) for row in mvs_residual["rows"])
        and all(row["wrong_typed_closed_but_boundary_rejected"] == ["in:depth_predictor.refine_unet:ch35|out:depth_predictor.to_disparity:ch1|L^-1"] for row in mvs_residual["rows"]),
        {
            "aggregate": mvs_residual_agg,
            "selected_labels": [row["selected_label"] for row in mvs_residual["rows"]],
            "typed_closed_wrong_interfaces": [row["wrong_typed_closed_but_boundary_rejected"] for row in mvs_residual["rows"]],
            "claim_boundary": mvs_residual["metadata"]["claim_boundary"],
        },
        [
            "experiments/mvsplat_joint_residual_replication_protocol.json",
            "experiments/mvsplat_joint_residual_replication_prereg.json",
            "experiments/mvsplat_joint_residual_replication.py",
            "results/mvsplat_joint_residual_replication/scene{0,1,2,3}.json",
            "results/mvsplat_joint_residual_replication_summary.json",
        ],
        checks,
    )

    ds_whole = load(R / "depthsplat_whole_module_joint_summary.json")
    ds_whole_agg = ds_whole["aggregate"]
    expected_ds_whole = "gaussian_regressor|arg0|ch3|L^1"
    check(
        "Prospectively frozen answer-free DepthSplat whole-model boundary-to-channel-to-type synthesis recovers gaussian_regressor:arg0:ch3:L^1 on 4/4 task-held-out scenes after 280 complete hypotheses, removing the supplied target module path for this tested interface",
        ds_whole["all_pass"]
        and ds_whole_agg["scene_searches"] == ds_whole_agg["successful_replications"] == 4
        and ds_whole_agg["candidate_searches"] == 280
        and ds_whole_agg["distinct_chunks"] == 4
        and ds_whole_agg["target_module_rank_max"] == 1
        and ds_whole_agg["all_candidates_native_exact"]
        and ds_whole_agg["all_answer_free"]
        and ds_whole["metadata"]["expected_selection"] == expected_ds_whole
        and all(row["candidate_count"] == 70 for row in ds_whole["rows"])
        and all(row["generated_location_count"] == 14 for row in ds_whole["rows"])
        and all(row["target_module_ranks"] == [1] for row in ds_whole["rows"])
        and all(row["selected_label"] == expected_ds_whole for row in ds_whole["rows"])
        and all(row["pass"] and all(row["checks"].values()) for row in ds_whole["rows"]),
        {
            "aggregate": ds_whole_agg,
            "selected_labels": [row["selected_label"] for row in ds_whole["rows"]],
            "target_module_ranks": [row["target_module_ranks"] for row in ds_whole["rows"]],
            "generated_location_counts": [row["generated_location_count"] for row in ds_whole["rows"]],
            "claim_boundary": ds_whole["metadata"]["claim_boundary"],
        },
        [
            "experiments/depthsplat_whole_module_joint_protocol.json",
            "experiments/depthsplat_whole_module_joint_prereg.json",
            "experiments/depthsplat_whole_module_joint.py",
            "experiments/summarize_depthsplat_whole_module_joint.py",
            "results/depthsplat_whole_module_joint/scene{0,1,2,3}.json",
            "results/depthsplat_whole_module_joint_summary.json",
        ],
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

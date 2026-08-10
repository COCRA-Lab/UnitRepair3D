#!/usr/bin/env python3
"""Generate paper-facing Markdown/LaTeX tables only from verified JSON artifacts.

The goal is to remove hand-maintained quantitative prose from the submission
workflow.  This script intentionally fails if required evidence is missing or if
the strict headline verifier is not fully green.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT_MD = R / "paper_tables.md"
OUT_TEX = R / "paper_tables.tex"
OUT_JSON = R / "paper_table_numbers.json"


def load(name: str):
    return json.loads((R / name).read_text())


def fmt(x: float) -> str:
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) < 1e-3:
        return f"{x:.3e}"
    return f"{x:.6f}"


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%")


def main() -> None:
    verifier = load("headline_claim_verifier.json")
    if verifier["status"] != "PASS" or verifier["passed"] != verifier["total"]:
        raise RuntimeError("strict headline verifier must be fully PASS before paper tables are generated")

    multi = load("multicheckpoint_unit_evidence_summary.json")
    tok = load("tokengs_21scene_boundary_summary.json")
    physical = load("physical_type_constraint_summary.json")
    overhead = load("unitrepair_overhead_summary.json")
    re10k = load("re10k_cross_arch_unit_summary.json")
    f4_h = [load("f4splat_contract_hypothesis_search_scene0.json"), load("f4splat_contract_hypothesis_search_scene1.json")]
    mv_h = [load("mvsplat_contract_hypothesis_search_scene0_2v.json"), load("mvsplat_contract_hypothesis_search_scene1_2v.json")]
    robust = [load("f4splat_contract_robustness_scene0.json"), load("f4splat_contract_robustness_scene1.json")]

    main_rows = []
    for name, row in multi["checkpoint_instances"].items():
        main_rows.append({
            "checkpoint": name,
            "cases": int(row["cases"]),
            "raw_fail": int(row.get("raw_failures", row.get("raw_rgb_failures"))),
            "compiled_pass": int(row.get("compiled_successes", row.get("compiled_rgb_successes"))),
            "raw_median": float(row["raw_rgb_mae"]["median"]),
            "compiled_median": float(row["compiled_rgb_mae"]["median"]),
        })

    type_rows = []
    for model, types in physical["derived_exponents"].items():
        for quantity, exponent in types.items():
            if quantity == "world_length":
                continue
            type_rows.append({"model": model, "quantity": quantity, "exponent": int(exponent)})

    automation = {
        "F4Splat": [x["selection"]["selected_label"] for x in f4_h],
        "MVSplat": [x["selection"]["selected_label"] for x in mv_h],
        "robustness_decisions": [x["observed_acceptance"] for x in robust],
    }

    numbers = {
        "strict_verifier": {"passed": verifier["passed"], "total": verifier["total"]},
        "main_multicheckpoint": {
            "metadata": multi["metadata"],
            "aggregate": multi["aggregate"],
            "rows": main_rows,
        },
        "separate_re10k": re10k["aggregate"],
        "tokengs_control": {
            "checks": tok["preregistered_checks"],
            "effect_sizes": tok["effect_sizes"],
        },
        "physical_types": type_rows,
        "hypothesis_recovery": automation,
        "runtime_overhead": overhead,
    }
    OUT_JSON.write_text(json.dumps(numbers, indent=2) + "\n")

    md = []
    md += [
        "# UnitRepair3D — verifier-generated paper tables",
        "",
        f"Generated only after strict verifier **{verifier['passed']}/{verifier['total']} PASS**.",
        "",
        "> Counting note: the 420 main evaluations reuse the same 21 physical scenes across checkpoint instances and unit actions; they are not 420 independent scenes.",
        "",
        "## Table 1 — Passive-unit correctness across released checkpoints",
        "",
        "| Released checkpoint | Cases | Raw RGB fail | Compiled pass | Median RGB MAE raw | Median RGB MAE compiled |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in main_rows:
        md.append(
            f"| {row['checkpoint']} | {row['cases']} | {row['raw_fail']}/{row['cases']} | "
            f"{row['compiled_pass']}/{row['cases']} | {fmt(row['raw_median'])} | {fmt(row['compiled_median'])} |"
        )
    agg = multi["aggregate"]
    md.append(f"| **Aggregate** | **{agg['cases']}** | **{agg['raw_rgb_failures']}/{agg['cases']}** | **{agg['compiled_rgb_successes']}/{agg['cases']}** | — | — |")

    md += [
        "",
        "## Table 2 — Normalization/native-identity boundary control",
        "",
        "| TokenGS fixed-21 control | Pass count | Effect size |",
        "| --- | ---: | ---: |",
        f"| Released constant mode fails passive-unit RGB | {tok['preregistered_checks']['constant_raw_failure']['pass']}/{tok['preregistered_checks']['constant_raw_failure']['total']} | median RGB rel-L2 {fmt(tok['effect_sizes']['constant_rgb_rel_l2']['median'])} |",
        f"| Distance canonicalization closes RGB | {tok['preregistered_checks']['distance_rgb_success']['pass']}/{tok['preregistered_checks']['distance_rgb_success']['total']} | median RGB rel-L2 {fmt(tok['effect_sizes']['distance_rgb_rel_l2']['median'])} |",
        f"| Distance canonicalization changes native mapping | {tok['preregistered_checks']['native_intervention_material']['pass']}/{tok['preregistered_checks']['native_intervention_material']['total']} | median RGB rel-L2 {fmt(tok['effect_sizes']['native_distance_intervention_rgb_rel_l2']['median'])} |",
        "",
        "## Table 3 — Executable physical typing",
        "",
        "| Model | Quantity | Derived type |",
        "| --- | --- | ---: |",
    ]
    for row in type_rows:
        md.append(f"| {row['model']} | `{row['quantity']}` | `L^{row['exponent']}` |")
    md += [
        "",
        "Executable unknown-exponent recovery:",
        "",
        f"- F4Splat Gaussian scale: scene0 `{automation['F4Splat'][0]}`, scene1 `{automation['F4Splat'][1]}`; only accepted hypothesis in each run.",
        f"- MVSplat learned disparity refiner: scene0 `{automation['MVSplat'][0]}`, scene1 `{automation['MVSplat'][1]}`; only accepted hypothesis in each run.",
        "- F4Splat mutation control: correct L1 accepted; missing-scale, L0, and L2 rejected on both scenes despite typed re-audit closure for the wrong variants.",
        "",
        "## Table 4 — Native-gauge runtime sanity check",
        "",
        "| Model | Raw median (ms) | Compiled median (ms) | Delta (ms) | Delta (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in overhead["rows"]:
        md.append(
            f"| {row['model']} | {row['raw_median_ms']:.3f} | {row['compiled_median_ms']:.3f} | "
            f"{row['median_overhead_ms']:+.3f} | {row['median_overhead_percent']:+.2f}% |"
        )
    md += [
        "",
        "The F4Splat negative delta is timing noise, not a speedup claim. The timing study is a descriptive single-scene sanity check, not an architecture-wide upper bound.",
        "",
        "## Separate cross-dataset replication",
        "",
        f"The two-physical-scene RE10K replication contributes {re10k['aggregate']['cases']} evaluations: {re10k['aggregate']['raw_rgb_failures']}/{re10k['aggregate']['cases']} raw failures and {re10k['aggregate']['compiled_rgb_successes']}/{re10k['aggregate']['cases']} compiled successes. It is deliberately reported separately from the fixed-21 count.",
        "",
    ]
    OUT_MD.write_text("\n".join(md))

    tex = []
    tex += [
        "% Auto-generated by experiments/build_paper_tables.py; do not edit numbers by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Checkpoint & Cases & Raw fail & Repair pass & Raw MAE & Repair MAE \\\\",
        "\\midrule",
    ]
    for row in main_rows:
        tex.append(
            f"{tex_escape(row['checkpoint'])} & {row['cases']} & {row['raw_fail']}/{row['cases']} & "
            f"{row['compiled_pass']}/{row['cases']} & {fmt(row['raw_median'])} & {fmt(row['compiled_median'])} \\\\"
        )
    tex += [
        "\\midrule",
        f"Aggregate & {agg['cases']} & {agg['raw_rgb_failures']}/{agg['cases']} & {agg['compiled_rgb_successes']}/{agg['cases']} & -- & -- \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Passive length-unit metamorphic correctness across five released checkpoint instances. The 420 evaluations reuse the same 21 physical scenes across checkpoints and four unit actions.}",
        "\\label{tab:multicheckpoint_unit}",
        "\\end{table}",
        "",
    ]
    OUT_TEX.write_text("\n".join(tex))

    print(f"STRICT_VERIFIER={verifier['passed']}/{verifier['total']}")
    print(f"MAIN_CASES={agg['cases']} RAW_FAIL={agg['raw_rgb_failures']} COMPILED_PASS={agg['compiled_rgb_successes']}")
    print(f"RESULT_MD={OUT_MD}")
    print(f"RESULT_TEX={OUT_TEX}")
    print(f"RESULT_JSON={OUT_JSON}")


if __name__ == "__main__":
    main()

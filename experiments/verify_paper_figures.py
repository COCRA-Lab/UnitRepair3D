#!/usr/bin/env python3
"""Fail-closed verifier for paper figure assets.

This script does not rerun model inference. It checks that the generated paper
figures are exactly tied to the already-certified evidence summary, that the
expected case counts and closure-selection outcomes are preserved, and that the
committed PDF/PNG bytes match the recorded SHA256 hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: str | Path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def add(checks: list[dict], name: str, ok: bool, observed, expected) -> None:
    checks.append({
        "name": name,
        "pass": bool(ok),
        "observed": observed,
        "expected": expected,
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/paper_figure_numbers.json")
    ap.add_argument("--out", default="results/paper_figure_verification.json")
    args = ap.parse_args()

    summary = load(args.summary)
    headline = load("results/headline_claim_verifier.json")
    checks: list[dict] = []

    strict = summary["metadata"]["strict_verifier"]
    add(
        checks,
        "figure generation is anchored to a fully passing strict verifier",
        strict == {"passed": 55, "total": 55}
        and headline.get("passed") == 55
        and headline.get("total") == 55,
        {"figure_summary": strict, "headline": {"passed": headline.get("passed"), "total": headline.get("total")}},
        {"passed": 55, "total": 55},
    )

    f1 = summary["figures"]["dl3dv99_raw_vs_compiled"]["numbers"]
    f1_counts = {
        model: {mode: int(f1[model][mode]["cases"]) for mode in ("raw", "compiled")}
        for model in ("DepthSplat", "MVSplat", "F4Splat")
    }
    add(
        checks,
        "DL3DV-99 figure preserves 198 raw and 198 compiled cases per architecture",
        all(v == {"raw": 198, "compiled": 198} for v in f1_counts.values()),
        f1_counts,
        {m: {"raw": 198, "compiled": 198} for m in f1_counts},
    )

    f2 = summary["figures"]["acid_visual_vs_geometry"]["numbers"]
    f2_counts = {
        "DepthSplat": {
            "total": int(f2["DepthSplat"]["total"]),
            "rgb_at_or_below_0.01": int(f2["DepthSplat"]["rgb_at_or_below_0.01"]),
        },
        "MVSplat": {
            "total": int(f2["MVSplat"]["total"]),
            "rgb_at_or_below_0.01": int(f2["MVSplat"]["rgb_at_or_below_0.01"]),
        },
    }
    expected_f2 = {
        "DepthSplat": {"total": 188, "rgb_at_or_below_0.01": 65},
        "MVSplat": {"total": 188, "rgb_at_or_below_0.01": 58},
    }
    add(
        checks,
        "ACID figure preserves the preregistered low-RGB counting outcome",
        f2_counts == expected_f2,
        f2_counts,
        expected_f2,
    )
    geom_ok = (
        float(f2["DepthSplat"]["low_rgb_geometry_min"]) > 0.05
        and float(f2["MVSplat"]["low_rgb_geometry_min"]) > 0.05
    )
    add(
        checks,
        "ACID low-RGB cases still contain strong geometric violations",
        geom_ok,
        {
            "DepthSplat_low_rgb_geometry_min": f2["DepthSplat"]["low_rgb_geometry_min"],
            "MVSplat_low_rgb_geometry_min": f2["MVSplat"]["low_rgb_geometry_min"],
        },
        "both minima > 0.05",
    )

    f3 = summary["figures"]["repair_closure_selection"]["numbers"]
    accepted = {
        model: sorted(name for name, row in candidates.items() if row["accepted"])
        for model, candidates in f3.items()
    }
    typed = {
        model: sorted(name for name, row in candidates.items() if row["typed_closure"])
        for model, candidates in f3.items()
    }
    expected_closures = {
        "DepthSplat": ["inverse_depth_refiner+gaussian_regressor+gaussian_size"],
        "MVSplat": ["both"],
    }
    add(
        checks,
        "repair-closure figure has one unique accepted complete closure per architecture",
        accepted == expected_closures and typed == expected_closures,
        {"accepted": accepted, "typed_closure": typed},
        expected_closures,
    )

    f4 = summary["figures"]["unit_abi_discovery_and_linking"]["numbers"]
    add(
        checks,
        "unit-ABI figure preserves 12/12 automatic candidate-generation replications and 8/8 internal-ABI multiscene passes",
        int(f4["scanner"]["combined_successes"]) == int(f4["scanner"]["combined_total"]) == 12
        and int(f4["scanner"]["input_rank1_successes"]) == int(f4["scanner"]["input_total"]) == 8
        and int(f4["scanner"]["f4_output_successes"]) == int(f4["scanner"]["f4_output_total"]) == 4
        and all(f4["replication"][m]["passes"] == f4["replication"][m]["scenes"] == 4 for m in ("depthsplat", "mvsplat"))
        and f4["replication"]["depthsplat"]["local_max_range"][1] == 0.0
        and f4["replication"]["mvsplat"]["local_max_range"][1] < 0.02
        and f4["development_global_grid"]["mvsplat"]["centimeter_strict_1e5_gate"] is False,
        f4,
        "12/12 candidate generation; 4/4 ABI replication/model; Depth local max 0; MVS local max <0.02; dev MVS strict gate remains FAIL",
    )

    f5 = summary["figures"]["contract_synthesis_cegis"]["numbers"]
    add(
        checks,
        "contract-synthesis figure preserves 12/12 cross-architecture joint synthesis, 4/4 DepthSplat whole-model module-to-type synthesis, the two semantic-oracle counterexamples, and 8/8 trace-bracket CEGIS closure",
        int(f5["joint"]["candidate_count"]) == 25
        and f5["joint"]["accepted_labels"] == ["scales|L^1"]
        and f5["joint"]["selected_label"] == "scales|L^1"
        and int(f5["joint"]["wrong_hypotheses_accepted"]) == 0
        and int(f5["joint"]["f4splat_replication_successes"]) == 4
        and int(f5["joint"]["f4splat_replication_hypotheses"]) == 100
        and int(f5["joint"]["depthsplat_replication_successes"]) == 4
        and int(f5["joint"]["depthsplat_replication_hypotheses"]) == 60
        and int(f5["joint"]["depthsplat_raw_orbit_exponent_mismatch_scenes"]) == 4
        and int(f5["joint"]["mvsplat_residual_replication_successes"]) == 4
        and int(f5["joint"]["mvsplat_residual_replication_hypotheses"]) == 120
        and int(f5["joint"]["mvsplat_typed_closed_wrong_interface_rejections"]) == 4
        and int(f5["joint"]["prospective_joint_synthesis_total_successes"]) == 12
        and int(f5["joint"]["prospective_joint_synthesis_total_hypotheses"]) == 280
        and int(f5["joint"]["depthsplat_whole_model_successes"]) == 4
        and int(f5["joint"]["depthsplat_whole_model_hypotheses"]) == 280
        and int(f5["joint"]["depthsplat_whole_model_target_rank_max"]) == 1
        and f5["joint"]["depthsplat_whole_model_expected_selection"] == "gaussian_regressor|arg0|ch3|L^1"
        and int(f5["cegis"]["runs"]) == int(f5["cegis"]["closed"]) == 8
        and f5["cegis"]["depthsplat_iterations"] == [2, 2, 2, 2]
        and f5["cegis"]["mvsplat_iterations"] == [1, 1, 1, 1]
        and f5["cegis"]["depthsplat_contract_count_trajectory"] == [0, 1, 3]
        and f5["cegis"]["mvsplat_contract_count_trajectory"] == [0, 2]
        and f5["cegis"]["no_repair_group_or_expected_closure_inputs"],
        f5,
        "joint: 12/12 across F4/Depth/MVS over 280 hypotheses; whole-model Depth 4/4 over 280 hypotheses with target rank 1; Depth raw k=2 vs semantic k=1 on 4/4; MVS typed-closed wrong I/O rejected on 4/4; CEGIS: 8/8 closed",
    )

    file_checks = []
    for fig_name, fig in summary["figures"].items():
        files = fig["files"]
        for ext in ("pdf", "png"):
            p = ROOT / files[ext]
            expected_hash = files[f"{ext}_sha256"]
            exists = p.is_file()
            size = p.stat().st_size if exists else 0
            observed_hash = sha256(p) if exists else None
            ok = exists and size > 10_000 and observed_hash == expected_hash
            file_checks.append({
                "figure": fig_name,
                "format": ext,
                "path": str(p.relative_to(ROOT)),
                "exists": exists,
                "bytes": size,
                "sha256": observed_hash,
                "expected_sha256": expected_hash,
                "pass": ok,
            })
    add(
        checks,
        "all ten final figure files exist, are nontrivial, and match recorded hashes",
        all(x["pass"] for x in file_checks) and len(file_checks) == 10,
        file_checks,
        "10 files; each >10kB; exact recorded SHA256",
    )

    passed = sum(1 for x in checks if x["pass"])
    result = {
        "passed": passed,
        "total": len(checks),
        "all_pass": passed == len(checks),
        "summary": args.summary,
        "checks": checks,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["all_pass"] else 1)


if __name__ == "__main__":
    main()

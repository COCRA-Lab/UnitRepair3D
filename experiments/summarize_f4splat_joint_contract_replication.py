#!/usr/bin/env python3
"""Summarize prospective task-held-out F4Splat joint contract replication."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "f4splat_joint_contract_replication_prereg.json"
PROTOCOL = ROOT / "experiments" / "f4splat_joint_contract_replication_protocol.json"
RUNNER = ROOT / "experiments" / "f4splat_joint_contract_replication.py"
LOCKED_PREREG_SHA = "64a724bced5759d2a16a2a9e4d9f5bddec7d29639bfb8d0cfcaf65625d349768"
LOCKED_PROTOCOL_SHA = "c08b3d0c57857b45e55640f9a00aded375c845d94dea91c2d58096e5103e410e"
LOCKED_RUNNER_SHA = "421e0f92bdb5d092c8e5111cf8ee7e2f0919a4e0c282f21b029f40348b8231bf"
OUT = ROOT / "results" / "f4splat_joint_contract_replication_summary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if sha256(PREREG) != LOCKED_PREREG_SHA:
        raise RuntimeError("replication preregistration changed after freeze")
    if sha256(PROTOCOL) != LOCKED_PROTOCOL_SHA:
        raise RuntimeError("replication execution protocol changed after freeze")
    if sha256(RUNNER) != LOCKED_RUNNER_SHA:
        raise RuntimeError("replication runner changed after freeze")
    pre = json.loads(PREREG.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    expected = pre["expected_replication_selection"]
    rows = []
    full_grid = len(protocol["candidate_exponents"])
    for i, spec in enumerate(protocol["scenes"]):
        p = ROOT / "results" / "f4splat_joint_contract_replication" / f"scene{i}.json"
        if not p.exists():
            raise FileNotFoundError(p)
        x = json.loads(p.read_text())
        md = x["metadata"]
        selection = x["selection"]
        accepted = list(selection["accepted_labels"])
        all_native = all(
            all(float(v) == 0.0 for v in c["native_identity_max_abs"].values())
            for c in x["candidates"].values()
        )
        no_leak = (
            md["candidate_generator_isolated"]
            and not md["candidate_generator_imports_unitrepair_contracts"]
            and not md["candidate_generator_reads_expected_candidate_set"]
            and md["evaluator_loaded_forbidden_semantic_modules"] == []
            and md["expected_target_visible_to_runner"] is False
        )
        grid_complete = x["candidate_count"] == len(x["generated_reliable_attributes"]) * full_grid
        unique_expected = selection["unique"] and selection["selected_label"] == expected and accepted == [expected]
        target = x["candidates"].get(expected)
        target_cert = bool(target and target["certificate"]["accepted"])
        rows.append(
            {
                "scene_index": i,
                "scene": spec["scene"],
                "chunk": spec["chunk"],
                "generated_reliable_attributes": x["generated_reliable_attributes"],
                "candidate_count": x["candidate_count"],
                "selection": selection,
                "all_candidates_native_exact": all_native,
                "no_semantic_answer_leakage": no_leak,
                "full_location_by_exponent_grid": grid_complete,
                "expected_candidate_certificate_passes": target_cert,
                "replication_success": unique_expected and target_cert and all_native and no_leak and grid_complete,
            }
        )

    successes = sum(r["replication_success"] for r in rows)
    checks = {
        "all_four_results_present": len(rows) == 4,
        "four_of_four_unique_expected_selection": successes == 4,
        "all_answer_free": all(r["no_semantic_answer_leakage"] for r in rows),
        "all_full_grids": all(r["full_location_by_exponent_grid"] for r in rows),
        "all_candidates_native_exact": all(r["all_candidates_native_exact"] for r in rows),
        "all_target_certificates_pass": all(r["expected_candidate_certificate_passes"] for r in rows),
        "distinct_chunks": len({r["chunk"] for r in rows}) == 4,
    }
    payload = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": LOCKED_PREREG_SHA,
            "execution_protocol": str(PROTOCOL.relative_to(ROOT)),
            "execution_protocol_sha256": LOCKED_PROTOCOL_SHA,
            "runner": str(RUNNER.relative_to(ROOT)),
            "runner_sha256": LOCKED_RUNNER_SHA,
            "expected_selection": expected,
            "expected_selection_absent_from_runner_protocol": pre["expected_selection_is_absent_from_execution_protocol"],
            "claim_boundary": pre["claim_boundary"],
        },
        "aggregate": {
            "scene_searches": len(rows),
            "successful_replications": successes,
            "candidate_searches": sum(r["candidate_count"] for r in rows),
            "distinct_chunks": len({r["chunk"] for r in rows}),
        },
        "rows": rows,
        "checks": checks,
        "all_pass": all(checks.values()),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

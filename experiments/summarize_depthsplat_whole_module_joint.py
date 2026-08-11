#!/usr/bin/env python3
"""Deterministically summarize prospective DepthSplat whole-model synthesis.

This script is intentionally written before held-out inference. The execution
runner never reads the separate expected-result preregistration; this summarizer
may read it only after result files exist, to score the frozen prediction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/depthsplat_whole_module_joint_protocol.json"
PREREG = ROOT / "experiments/depthsplat_whole_module_joint_prereg.json"
RUNNER = ROOT / "experiments/depthsplat_whole_module_joint.py"
RESULT_DIR = ROOT / "results/depthsplat_whole_module_joint"
OUT = ROOT / "results/depthsplat_whole_module_joint_summary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text())
    prereg = json.loads(PREREG.read_text())
    expected = prereg["expected"]

    if sha256(PROTOCOL) != prereg["execution_protocol_sha256"]:
        raise RuntimeError("execution protocol hash drift")
    if sha256(RUNNER) != prereg["execution_runner_sha256"]:
        raise RuntimeError("execution runner hash drift")

    expected_label = (
        f"{expected['module_path']}|{expected['input_port']}|"
        f"ch{expected['channel']}|L^{expected['physical_exponent']}"
    )
    rows = []
    for i, scene_spec in enumerate(protocol["scenes"]):
        path = RESULT_DIR / f"scene{i}.json"
        if not path.is_file():
            raise RuntimeError(f"missing prospective result: {path}")
        result = json.loads(path.read_text())
        ranked = result["whole_model_ranked_candidates"]
        locations = result["generated_candidate_locations"]
        candidates = result["candidates"]
        target_module_ranks = [
            rank for rank, row in enumerate(ranked, 1)
            if row["module_path"] == expected["module_path"]
        ]
        target_locations = [
            row for row in locations
            if row["module_path"] == expected["module_path"]
            and row["input_port"] == expected["input_port"]
            and int(row["channel"]) == int(expected["channel"])
        ]
        expected_grid = len(locations) * len(protocol["candidate_exponents"])
        checks = {
            "protocol_hash": result["metadata"]["protocol_sha256"] == prereg["execution_protocol_sha256"],
            "scene_identity": result["metadata"]["chunk"] == scene_spec["chunk"] and result["metadata"]["scene"] == scene_spec["scene"],
            "expected_target_hidden_from_runner": result["metadata"]["expected_target_visible_to_runner"] is False and result["metadata"]["full_target_semantic_contract_loaded"] is False,
            "top_k_complete": len(ranked) == int(protocol["candidate_generator_top_modules"]),
            "target_module_in_frozen_top_k": bool(target_module_ranks) and min(target_module_ranks) <= int(expected["module_must_be_within_frozen_top_k"]),
            "target_channel_generated": len(target_locations) == 1,
            "complete_grid": int(result["candidate_count"]) == expected_grid == len(candidates),
            "unique_expected_selection": result["selection"]["unique"] is True and result["selection"]["selected_label"] == expected_label,
            "all_candidates_native_exact": all(all(float(v) == 0.0 for v in row["native_identity"].values()) for row in candidates.values()),
            "selected_typed_closed": candidates[expected_label]["typed_reaudit"]["failed_typed_ports"] == 0 if expected_label in candidates else False,
            "selected_boundary_accepted": candidates[expected_label]["certificate"]["accepted"] is True if expected_label in candidates else False,
            "wrong_candidates_rejected": all((label == expected_label) or (not row["certificate"]["accepted"]) for label, row in candidates.items()),
        }
        rows.append({
            "scene_index": i,
            "chunk": scene_spec["chunk"],
            "scene": scene_spec["scene"],
            "target_module_ranks": target_module_ranks,
            "generated_location_count": len(locations),
            "candidate_count": len(candidates),
            "selected_label": result["selection"]["selected_label"],
            "checks": checks,
            "pass": all(checks.values()),
        })

    payload = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": sha256(PROTOCOL),
            "expected_preregistration": str(PREREG.relative_to(ROOT)),
            "expected_preregistration_sha256": sha256(PREREG),
            "gpu_runner": str(RUNNER.relative_to(ROOT)),
            "gpu_runner_sha256": sha256(RUNNER),
            "expected_selection": expected_label,
            "claim_boundary": protocol["claim_boundary"],
        },
        "rows": rows,
        "aggregate": {
            "scene_searches": len(rows),
            "successful_replications": sum(int(r["pass"]) for r in rows),
            "candidate_searches": sum(int(r["candidate_count"]) for r in rows),
            "distinct_chunks": len({r["chunk"] for r in rows}),
            "target_module_rank_max": max((min(r["target_module_ranks"]) for r in rows if r["target_module_ranks"]), default=None),
            "all_candidates_native_exact": all(r["checks"]["all_candidates_native_exact"] for r in rows),
            "all_answer_free": all(r["checks"]["expected_target_hidden_from_runner"] for r in rows),
        },
        "all_pass": all(r["pass"] for r in rows),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if payload["all_pass"] else 1)


if __name__ == "__main__":
    main()

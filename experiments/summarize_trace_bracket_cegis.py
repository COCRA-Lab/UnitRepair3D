#!/usr/bin/env python3
"""Summarize prospective trace-bracket CEGIS closure synthesis."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "trace_bracket_cegis_protocol.json"
LOCKED_SHA = "d160677116a7838ff76b83107ac22d7cd845c880cba9ca734883f189443051be"
IN_DIR = ROOT / "results" / "trace_bracket_cegis"
OUT = ROOT / "results" / "trace_bracket_cegis_summary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if sha256(PROTOCOL) != LOCKED_SHA:
        raise RuntimeError("trace-bracket CEGIS protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    expected = [(model, i, row) for model in ("depthsplat", "mvsplat") for i, row in enumerate(pre["scenes"][model])]
    files = [(model, i, row, IN_DIR / f"{model}_scene{i}.json") for model, i, row in expected]
    missing = [str(path.relative_to(ROOT)) for _, _, _, path in files if not path.exists()]
    if missing:
        payload = {
            "status": "INCOMPLETE",
            "metadata": {"protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": LOCKED_SHA},
            "expected_runs": len(files),
            "present_runs": len(files) - len(missing),
            "missing": missing,
        }
        OUT.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2))
        raise SystemExit(2)

    rows = []
    for model, i, scene_row, path in files:
        d = json.loads(path.read_text())
        m = d["metadata"]
        if m["protocol_sha256"] != LOCKED_SHA or m["model"] != model or m["scene"] != scene_row["scene"]:
            raise RuntimeError(f"CEGIS artifact identity mismatch: {path}")
        rows.append({
            "model": model,
            "scene_index": i,
            "scene": m["scene"],
            "chunk": m["chunk"],
            "closed": bool(d["closed"]),
            "iterations": int(d["iterations"]),
            "final_contract_names": list(d["final_contract_names"]),
            "trajectory_contract_sets": [step["installed_contract_names"] for step in d["trajectory"]],
            "trajectory_proposals": [step.get("proposal") for step in d["trajectory"] if "proposal" in step],
            "final_certificate": d["trajectory"][-1]["certificate"],
            "reads_repair_group_fields": bool(m["reads_repair_group_fields"]),
            "reads_expected_closure": bool(m["reads_expected_closure"]),
            "enumerates_all_subsets": bool(m["enumerates_all_subsets"]),
            "source": str(path.relative_to(ROOT)),
        })

    closed = sum(int(r["closed"] and r["final_certificate"]["accepted"]) for r in rows)
    no_manual_grouping_inputs = all(
        not r["reads_repair_group_fields"] and not r["reads_expected_closure"] and not r["enumerates_all_subsets"]
        for r in rows
    )
    within_budget = all(r["iterations"] <= int(pre["max_iterations"]) for r in rows)
    native_exact = all(r["final_certificate"]["native_identity"] for r in rows)
    typed_closed = all(r["final_certificate"]["typed_closure"] for r in rows)
    boundaries_pass = all(all(x["passed"] for x in r["final_certificate"]["boundary_checks"]) for r in rows)
    payload = {
        "status": "PASS" if closed == len(rows) and no_manual_grouping_inputs and within_budget and native_exact and typed_closed and boundaries_pass else "FAIL",
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_SHA,
            "algorithm": pre["algorithm"],
            "runs": len(rows),
            "claim_boundary": pre["claim_boundary"],
            "no_expected_closure_used_for_acceptance": True,
        },
        "aggregate": {
            "runs": len(rows),
            "closed": closed,
            "no_repair_group_or_expected_closure_inputs": no_manual_grouping_inputs,
            "all_within_iteration_budget": within_budget,
            "all_native_exact": native_exact,
            "all_typed_closed": typed_closed,
            "all_boundary_checks_pass": boundaries_pass,
            "depthsplat_iterations": [r["iterations"] for r in rows if r["model"] == "depthsplat"],
            "mvsplat_iterations": [r["iterations"] for r in rows if r["model"] == "mvsplat"],
            "depthsplat_final_contract_sets": [r["final_contract_names"] for r in rows if r["model"] == "depthsplat"],
            "mvsplat_final_contract_sets": [r["final_contract_names"] for r in rows if r["model"] == "mvsplat"],
        },
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"status": payload["status"], "metadata": payload["metadata"], "aggregate": payload["aggregate"]}, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

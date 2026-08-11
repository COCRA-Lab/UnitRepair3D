#!/usr/bin/env python3
"""Replay a trace-bracketing closure rule on prior prospective artifacts.

This is *retrospective algorithm-development evidence*, not a new prospective
experiment.  The rule deliberately ignores candidate labels, repair_group
fields, and expected-closure fields.  It uses only:

1. the full typed execution trace under the current installed contract set;
2. the first failing typed output; and
3. the nearest preceding reliable dimensionful typed input.

Those two endpoints bracket a frozen learned interface.  Their semantic
contracts are added atomically, the matching previously evaluated state is
looked up structurally by its installed module-contract names, and the process
repeats until the independent certificate accepts or the rule becomes
ambiguous.

The purpose of this replay is to decide whether this generic grouping rule is
stable enough to preregister on new scenes.  It must not be reported as
prospective evidence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.trace_bracket import extend_contract_set, propose_trace_bracket
IN_DIR = ROOT / "results" / "repair_group_multiscene"
OUT = ROOT / "results" / "trace_bracket_closure_replay.json"


def module_names(candidate: dict) -> frozenset[str]:
    return frozenset(x["name"] for x in candidate["plan"]["module_contracts"])


def state_index(payload: dict) -> dict[frozenset[str], dict]:
    out: dict[frozenset[str], dict] = {}
    for candidate in payload["candidates"].values():
        key = module_names(candidate)
        if key in out:
            raise RuntimeError(f"duplicate installed-contract state: {sorted(key)}")
        out[key] = candidate
    return out


def replay(path: Path) -> dict:
    payload = json.loads(path.read_text())
    states = state_index(payload)
    current = frozenset()
    if current not in states:
        raise RuntimeError(f"no zero-module-contract starting state in {path}")
    trajectory = []
    seen = set()
    while True:
        if current in seen:
            raise RuntimeError(f"cycle in trace-bracket replay: {path}")
        seen.add(current)
        state = states.get(current)
        if state is None:
            raise RuntimeError(
                f"trace bracket requested a state not present in retrospective artifact: {sorted(current)}"
            )
        cert = state["certificate"]
        step = {
            "installed_contract_names": sorted(current),
            "failed_typed_ports": state["full_contract_reaudit"]["failed_typed_ports"],
            "certificate_accepted": bool(cert["accepted"]),
            "certificate_rejection_reasons": list(cert["rejection_reasons"]),
        }
        if cert["accepted"]:
            trajectory.append(step)
            return {
                "closed": True,
                "iterations": len(trajectory) - 1,
                "final_contract_names": sorted(current),
                "trajectory": trajectory,
            }
        proposal = propose_trace_bracket(state["full_contract_reaudit"]["rows"])
        new = frozenset(extend_contract_set(current, proposal))
        step["proposal"] = proposal.to_dict()
        step["next_contract_names"] = sorted(new)
        trajectory.append(step)
        if new == current:
            raise RuntimeError(f"trace bracket made no progress: {path}")
        current = new


def main() -> None:
    rows = []
    for model in ("depthsplat", "mvsplat"):
        for i in range(4):
            path = IN_DIR / f"{model}_scene{i}.json"
            result = replay(path)
            rows.append(
                {
                    "model": model,
                    "scene_index": i,
                    "source": str(path.relative_to(ROOT)),
                    **result,
                }
            )
    aggregate = {
        "artifact_replays": len(rows),
        "closed": sum(int(row["closed"]) for row in rows),
        "depthsplat_iterations": [row["iterations"] for row in rows if row["model"] == "depthsplat"],
        "mvsplat_iterations": [row["iterations"] for row in rows if row["model"] == "mvsplat"],
        "all_depthsplat_final_contract_sets_identical": len({tuple(row["final_contract_names"]) for row in rows if row["model"] == "depthsplat"}) == 1,
        "all_mvsplat_final_contract_sets_identical": len({tuple(row["final_contract_names"]) for row in rows if row["model"] == "mvsplat"}) == 1,
    }
    payload = {
        "metadata": {
            "role": "retrospective algorithm-development replay over previously prospectively collected closure artifacts",
            "reads_candidate_labels": False,
            "reads_repair_group_fields": False,
            "reads_expected_closure_fields": False,
            "selection_signal": "execution-order first typed output counterexample plus nearest preceding reliable dimensionful typed input",
            "claim_boundary": "This replay may motivate a new prospective CEGIS protocol; it is not itself prospective evidence and does not automate semantic type/location discovery.",
        },
        "aggregate": aggregate,
        "rows": rows,
    }
    payload["all_pass"] = (
        aggregate["artifact_replays"] == aggregate["closed"] == 8
        and aggregate["depthsplat_iterations"] == [2, 2, 2, 2]
        and aggregate["mvsplat_iterations"] == [1, 1, 1, 1]
        and aggregate["all_depthsplat_final_contract_sets_identical"]
        and aggregate["all_mvsplat_final_contract_sets_identical"]
    )
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

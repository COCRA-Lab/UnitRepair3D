#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    paths = sorted(RESULTS.glob("audit_compile_*_scene*_?v.json"))
    rows = [load(p) | {"_path": str(p.relative_to(ROOT))} for p in paths]
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["metadata"]["model"]].append(row)

    summary = {
        "metadata": {
            "num_runs": len(rows),
            "models": sorted(by_model),
            "selection_policy": "all repair groups touched by raw failing typed ports",
            "literal_policy": "all declared nonzero-dimensional literals",
        },
        "models": {},
    }
    for model, items in sorted(by_model.items()):
        selected = [tuple(x["automatic_selection"]["selected_repair_groups"]) for x in items]
        first = [
            None if x["raw"]["first_failure"] is None
            else x["raw"]["first_failure"]["contract_name"]
            for x in items
        ]
        summary["models"][model] = {
            "runs": len(items),
            "scene_view_pairs": sorted([
                [x["metadata"]["scene_index"], x["metadata"]["views"]] for x in items
            ]),
            "first_failure_counts": dict(Counter(first)),
            "selected_group_set_counts": {
                " | ".join(k): v for k, v in Counter(selected).items()
            },
            "selection_stable_across_runs": len(set(selected)) == 1,
            "selected_all_declared_groups_runs": sum(
                bool(x["automatic_selection"]["selected_all_declared_groups"]) for x in items
            ),
            "raw_failure_runs": sum(bool(x["closure"]["raw_has_failure"]) for x in items),
            "zero_failed_ports_after_compile_runs": sum(
                bool(x["closure"]["repaired_has_zero_failed_typed_ports"]) for x in items
            ),
            "native_identity_certificate_runs": sum(
                bool(x["closure"]["compiled_native_identity_by_construction"]) for x in items
            ),
            "raw_failed_port_counts": [x["raw"]["failed_typed_ports"] for x in items],
            "repaired_failed_port_counts": [x["repaired"]["failed_typed_ports"] for x in items],
            "conversion_counts": [
                x["automatic_selection"]["plan"]["conversion_count"] for x in items
            ],
            "paths": [x["_path"] for x in items],
        }

    compiler_files = {
        "DepthSplat": RESULTS / "depthsplat_unitrepair_compiler_validation.json",
        "MVSplat": RESULTS / "mvsplat_unitrepair_compiler_validation.json",
    }
    summary["compiler_vs_manual"] = {}
    for model, path in compiler_files.items():
        if path.exists():
            value = load(path)
            summary["compiler_vs_manual"][model] = {
                "all_exact": value.get("all_exact"),
                "scales": [r["scale"] for r in value.get("rows", [])],
                "path": str(path.relative_to(ROOT)),
            }

    out = RESULTS / "audit_compile_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

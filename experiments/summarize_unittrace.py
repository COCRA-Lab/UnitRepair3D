#!/usr/bin/env python3
"""Aggregate the tracked two-scene UnitTrace experiments."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(model: str, mode: str, scene: int) -> dict:
    return json.loads((RESULTS / f"unittrace_{model}_{mode}_scene{scene}_2v.json").read_text())


def main() -> None:
    output: dict[str, dict] = {"protocol": {
        "scenes": [0, 1],
        "views": 2,
        "scales": [0.3, 0.8, 1.25, 3.0],
        "candidate_exponents": [-2, -1, 0, 1, 2],
    }, "models": {}}

    for model in ("depthsplat", "mvsplat"):
        model_out: dict[str, dict] = {}
        per_mode: dict[str, dict[str, list[float]]] = {}
        best_mode: dict[str, dict[str, list[int]]] = {}
        for mode in ("raw", "dimensional"):
            gaps: dict[str, list[float]] = {}
            best: dict[str, list[int]] = {}
            semantics: dict[str, int] = {}
            for scene in (0, 1):
                data = load(model, mode, scene)
                for row in data["nodes"]:
                    node = row["node"]
                    gaps.setdefault(node, []).append(float(row["semantic_gap"]))
                    best.setdefault(node, []).append(int(row["best_fit_exponent"]))
                    semantics[node] = int(row["semantic_exponent"])
            per_mode[mode] = gaps
            best_mode[mode] = best
            model_out[mode] = {
                node: {
                    "semantic_exponent": semantics[node],
                    "semantic_gap_mean": sum(vals) / len(vals),
                    "best_fit_exponents": best[node],
                }
                for node, vals in gaps.items()
            }

        reductions = {}
        for node in per_mode["raw"]:
            raw = sum(per_mode["raw"][node]) / len(per_mode["raw"][node])
            fixed = sum(per_mode["dimensional"][node]) / len(per_mode["dimensional"][node])
            reductions[node] = raw / fixed if fixed > 0 else None
        model_out["semantic_gap_reduction_raw_over_dimensional"] = reductions
        output["models"][model] = model_out

    path = RESULTS / "unittrace_summary.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()

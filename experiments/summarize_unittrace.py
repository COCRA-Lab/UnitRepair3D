#!/usr/bin/env python3
"""Aggregate the tracked multi-scene, multi-view UnitTrace experiments."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCENES = (0, 1)
VIEWS = (2, 4, 6)
MODES = ("raw", "dimensional")
MODELS = ("depthsplat", "mvsplat")


def load(model: str, mode: str, scene: int, views: int) -> dict:
    return json.loads(
        (RESULTS / f"unittrace_{model}_{mode}_scene{scene}_{views}v.json").read_text()
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    output: dict = {
        "protocol": {
            "scenes": list(SCENES),
            "views": list(VIEWS),
            "scales": [0.3, 0.8, 1.25, 3.0],
            "candidate_exponents": [-2, -1, 0, 1, 2],
            "cases_per_model_mode": len(SCENES) * len(VIEWS),
        },
        "models": {},
    }

    for model in MODELS:
        model_out: dict = {}
        per_mode: dict[str, dict[str, list[float]]] = {}
        for mode in MODES:
            gaps: dict[str, list[float]] = {}
            cases: dict[str, list[dict]] = {}
            semantics: dict[str, int] = {}
            for views in VIEWS:
                for scene in SCENES:
                    data = load(model, mode, scene, views)
                    for row in data["nodes"]:
                        node = row["node"]
                        gap = float(row["semantic_gap"])
                        gaps.setdefault(node, []).append(gap)
                        cases.setdefault(node, []).append(
                            {
                                "scene": scene,
                                "views": views,
                                "semantic_gap": gap,
                                "best_fit_exponent": int(row["best_fit_exponent"]),
                                "best_fit_gap": float(row["best_fit_gap"]),
                            }
                        )
                        semantics[node] = int(row["semantic_exponent"])
            per_mode[mode] = gaps
            model_out[mode] = {
                node: {
                    "semantic_exponent": semantics[node],
                    "semantic_gap_mean": mean(vals),
                    "semantic_gap_min": min(vals),
                    "semantic_gap_max": max(vals),
                    "best_fit_exponents": [c["best_fit_exponent"] for c in cases[node]],
                    "best_fit_matches_semantic_count": sum(
                        c["best_fit_exponent"] == semantics[node] for c in cases[node]
                    ),
                    "case_count": len(cases[node]),
                    "cases": cases[node],
                }
                for node, vals in gaps.items()
            }

        reductions = {}
        for node in per_mode["raw"]:
            raw = mean(per_mode["raw"][node])
            fixed = mean(per_mode["dimensional"][node])
            reductions[node] = raw / fixed if fixed > 0 else None
        model_out["semantic_gap_reduction_raw_over_dimensional"] = reductions
        output["models"][model] = model_out

    path = RESULTS / "unittrace_summary.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()

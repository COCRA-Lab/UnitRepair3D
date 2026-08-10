#!/usr/bin/env python3
"""Aggregate the preregistered TokenGS fixed-21-scene boundary control."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "results" / "tokengs_21scene"
OUT = ROOT / "results" / "tokengs_21scene_boundary_summary.json"
PREREG = ROOT / "experiments" / "tokengs_21scene_boundary_prereg.json"
MANIFEST = ROOT / "experiments" / "dl3dv_prevalence_manifest.json"


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty metric list")
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def main() -> None:
    prereg = json.loads(PREREG.read_text())
    manifest = json.loads(MANIFEST.read_text())
    expected_chunks = [x["file"].removesuffix(".torch") for x in manifest["chunks"]]
    files = [IN_DIR / f"tokengs_boundary_{chunk}.json" for chunk in expected_chunks]
    missing = [str(p.relative_to(ROOT)) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing preregistered TokenGS chunks: {missing}")

    rows = []
    for path in files:
        payload = json.loads(path.read_text())
        rows.extend(payload["rows"])

    observed_scenes = [row["scene"] for row in rows]
    expected_scene_count = int(manifest["expected_scenes"])
    if len(observed_scenes) != expected_scene_count:
        raise RuntimeError(
            f"TokenGS scene count does not match frozen manifest: "
            f"{len(observed_scenes)} != {expected_scene_count}"
        )
    if len(observed_scenes) != len(set(observed_scenes)):
        raise RuntimeError("duplicate TokenGS scene in fixed-21 aggregation")
    observed_chunks = {row["chunk"] for row in rows}
    expected_chunk_files = {x["file"] for x in manifest["chunks"]}
    if observed_chunks != expected_chunk_files:
        raise RuntimeError("TokenGS chunk set does not exactly match the frozen manifest")

    scale_rows = [entry for row in rows for entry in row["scales"].values()]
    expected_cases = expected_scene_count * len(prereg["unit_scales"])
    if len(scale_rows) != expected_cases:
        raise RuntimeError(f"expected {expected_cases} scene-scale cases, got {len(scale_rows)}")

    check_names = tuple(scale_rows[0]["checks"])
    check_counts = {
        name: sum(bool(entry["checks"][name]) for entry in scale_rows)
        for name in check_names
    }
    native_count = sum(bool(row["native_intervention_material"]) for row in rows)

    metric_values = {
        "constant_rgb_rel_l2": [
            float(entry["constant_after_external_undo"]["rgb_rel_l2"])
            for entry in scale_rows
        ],
        "distance_rgb_rel_l2": [
            float(entry["distance_internal_gcg"]["rgb_rel_l2"])
            for entry in scale_rows
        ],
        "distance_means_rel_l2": [
            float(entry["distance_internal_gcg"]["means_rel_l2"])
            for entry in scale_rows
        ],
        "distance_scales_rel_l2": [
            float(entry["distance_internal_gcg"]["scales_rel_l2"])
            for entry in scale_rows
        ],
        "native_distance_intervention_rgb_rel_l2": [
            float(row["native_distance_intervention"]["rgb_rel_l2"])
            for row in rows
        ],
    }

    result = {
        "metadata": {
            "model": "TokenGS released dl3dv_latent_2v_ssim checkpoint",
            "protocol": str(PREREG.relative_to(ROOT)),
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "files": len(files),
            "scenes": len(rows),
            "unit_scales": prereg["unit_scales"],
            "scene_scale_cases": len(scale_rows),
            "interpretation": (
                "distance mode is a deterministic canonicalization control: it closes the "
                "scale orbit but materially changes the released checkpoint's native mapping, "
                "so it is not counted as an identity-preserving UnitRepair success"
            ),
        },
        "preregistered_checks": {
            **{name: {"pass": count, "total": len(scale_rows)} for name, count in check_counts.items()},
            "native_intervention_material": {"pass": native_count, "total": len(rows)},
            "all_preregistered_case_checks_pass": all(count == len(scale_rows) for count in check_counts.values()),
            "all_native_interventions_material": native_count == len(rows),
        },
        "effect_sizes": {name: stats(values) for name, values in metric_values.items()},
        "evidence_files": [str(p.relative_to(ROOT)) for p in files],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

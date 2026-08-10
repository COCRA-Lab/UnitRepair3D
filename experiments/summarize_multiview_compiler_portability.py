#!/usr/bin/env python3
"""Aggregate the preregistered 4/6-view UnitRepair portability certificates.

This script performs no model inference.  It verifies that the on-disk paired
certificates exactly cover the preregistered model/scene/view grid and reports
raw failure, compiled closure, native identity, and unchanged contract hashes.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "multiview_compiler_portability"
PREREG = ROOT / "experiments" / "multiview_compiler_portability_prereg.json"
OUT = ROOT / "results" / "multiview_compiler_portability_summary.json"


def stats(values: list[float]) -> dict:
    return {
        "min": min(values),
        "median": median(values),
        "max": max(values),
    }


def main() -> None:
    prereg = json.loads(PREREG.read_text())
    expected = {
        (model, int(scene), int(views))
        for model in prereg["models"]
        for scene in prereg["scene_indices"]
        for views in prereg["context_views"]
    }
    files = sorted(RESULT_DIR.glob("*.json"))
    rows = [json.loads(path.read_text()) for path in files]
    observed = {
        (row["metadata"]["model"], int(row["metadata"]["scene_index"]), int(row["metadata"]["views"]))
        for row in rows
    }
    duplicate_free = len(observed) == len(rows)
    exact_grid = observed == expected and duplicate_free

    per_model: dict[str, dict] = {}
    all_native = True
    all_specs = True
    all_raw = True
    all_compiled = True
    scale_cases = 0
    for model in prereg["models"]:
        subset = [row for row in rows if row["metadata"]["model"] == model]
        raw_rgb: list[float] = []
        compiled_rgb: list[float] = []
        native_max: list[float] = []
        spec_ok = []
        geometry_ok = []
        raw_ok = []
        compiled_ok = []
        for row in subset:
            checks = row["checks"]
            spec_ok.append(bool(checks["spec_hash_unchanged"]))
            raw_ok.append(bool(checks["all_raw_rgb_fail"]))
            compiled_ok.append(bool(checks["all_compiled_rgb_pass"]))
            if "all_compiled_geometry_pass" in checks:
                geometry_ok.append(bool(checks["all_compiled_geometry_pass"]))
            native_max.extend(float(v) for v in row["native_identity"].values())
            raw_rgb.extend(float(metrics["rgb_mae"]) for metrics in row["raw"].values())
            compiled_rgb.extend(float(metrics["rgb_mae"]) for metrics in row["compiled"].values())
            scale_cases += len(row["raw"])
        model_native = bool(subset) and max(native_max, default=float("inf")) == 0.0
        model_specs = bool(subset) and all(spec_ok)
        model_raw = bool(subset) and all(raw_ok)
        model_compiled = bool(subset) and all(compiled_ok) and all(geometry_ok or [True])
        all_native &= model_native
        all_specs &= model_specs
        all_raw &= model_raw
        all_compiled &= model_compiled
        per_model[model] = {
            "certificates": len(subset),
            "scale_cases": sum(len(row["raw"]) for row in subset),
            "view_counts": sorted({int(row["metadata"]["views"]) for row in subset}),
            "scene_indices": sorted({int(row["metadata"]["scene_index"]) for row in subset}),
            "native_identity_max_abs": max(native_max, default=None),
            "spec_hash_unchanged": model_specs,
            "all_raw_rgb_fail": model_raw,
            "all_compiled_pass": model_compiled,
            "raw_rgb_mae": stats(raw_rgb),
            "compiled_rgb_mae": stats(compiled_rgb),
        }

    payload = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "expected_certificates": len(expected),
            "expected_scale_cases": len(expected) * len(prereg["unit_scales"]),
            "independent_physical_scenes": len(prereg["scene_indices"]),
            "models": list(prereg["models"]),
            "view_counts": prereg["context_views"],
            "scales": prereg["unit_scales"],
            "counting_note": "16 scene-view-scale cases are not 16 independent physical scenes.",
        },
        "observed_certificates": len(rows),
        "observed_scale_cases": scale_cases,
        "exact_preregistered_grid": exact_grid,
        "all_spec_hashes_unchanged": all_specs,
        "all_native_identity_exact": all_native,
        "all_raw_rgb_fail": all_raw,
        "all_compiled_pass": all_compiled,
        "all_pass": exact_grid
        and len(rows) == len(expected)
        and scale_cases == len(expected) * len(prereg["unit_scales"])
        and all_specs
        and all_native
        and all_raw
        and all_compiled,
        "models": per_model,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

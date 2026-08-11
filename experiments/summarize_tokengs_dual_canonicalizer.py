#!/usr/bin/env python3
"""Summarize the preregistered TokenGS dual-canonicalizer identifiability test."""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "tokengs_dual_canonicalizer_protocol.json"
RUNNER = ROOT / "experiments" / "tokengs_dual_canonicalizer.py"
LOCKED_PROTOCOL_SHA = "858a1970b17a8bba4d312e050ff2b1926537667a8e456f401c26f87d9fe32c1d"
LOCKED_RUNNER_SHA = "e508e5774b09877d7d0898ab5ed41d6a1c745b1f96baaa4bbd1cfd0213e00ec6"
OUT = ROOT / "results" / "tokengs_dual_canonicalizer_summary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    vals = [float(x) for x in values]
    return {"min": min(vals), "median": statistics.median(vals), "max": max(vals)}


def main() -> None:
    if sha256(PROTOCOL) != LOCKED_PROTOCOL_SHA:
        raise RuntimeError("dual-canonicalizer protocol changed after freeze")
    if sha256(RUNNER) != LOCKED_RUNNER_SHA:
        raise RuntimeError("dual-canonicalizer runner changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    manifest = json.loads((ROOT / pre["source_manifest"]).read_text())
    files = []
    rows = []
    for item in manifest["chunks"]:
        chunk = item["file"]
        p = ROOT / "results" / "tokengs_dual_canonicalizer" / f"tokengs_dual_{chunk.removesuffix('.torch')}.json"
        if not p.exists():
            raise FileNotFoundError(p)
        payload = json.loads(p.read_text())
        if payload["metadata"]["protocol_sha256"] != LOCKED_PROTOCOL_SHA:
            raise RuntimeError(f"protocol hash mismatch in {p}")
        rows.extend(payload["rows"])
        files.append(str(p.relative_to(ROOT)))

    expected_scenes = int(pre["scenes"])
    scales = [str(float(x)) for x in pre["unit_scales"]]
    counters = {
        "distance_rgb": 0,
        "distance_means": 0,
        "distance_scales": 0,
        "bound_rgb": 0,
        "bound_means": 0,
        "bound_scales": 0,
    }
    distance_rgb = []
    distance_means = []
    distance_scales = []
    bound_rgb = []
    bound_means = []
    bound_scales = []
    native_names = ["constant_vs_distance", "constant_vs_bound", "distance_vs_bound"]
    native_counts = {k: 0 for k in native_names}
    native_rgb = {k: [] for k in native_names}
    factor_ratios = {"bound_over_distance": [], "constant_over_distance": [], "constant_over_bound": []}

    for row in rows:
        meta = row["meta"]
        fd = float(meta["distance"]["factor"])
        fb = float(meta["bound"]["factor"])
        fc = float(meta["constant"]["factor"])
        factor_ratios["bound_over_distance"].append(fb / fd)
        factor_ratios["constant_over_distance"].append(fc / fd)
        factor_ratios["constant_over_bound"].append(fc / fb)
        for name in native_names:
            native_rgb[name].append(float(row["native_pairwise"][name]["rgb_rel_l2"]))
            native_counts[name] += int(bool(row["native_checks"][name + "_material"]))
        for s in scales:
            z = row["scales"][s]
            for k, v in z["checks"].items():
                counters[k] += int(bool(v))
            d = z["distance_internal_gcg"]
            b = z["bound_internal_gcg"]
            distance_rgb.append(float(d["rgb_rel_l2"]))
            distance_means.append(float(d["means_rel_l2"]))
            distance_scales.append(float(d["scales_rel_l2"]))
            bound_rgb.append(float(b["rgb_rel_l2"]))
            bound_means.append(float(b["means_rel_l2"]))
            bound_scales.append(float(b["scales_rel_l2"]))

    scene_scale_cases = len(rows) * len(scales)
    checks = {
        "all_21_scenes_present": len(rows) == expected_scenes == 21,
        "distance_rgb_84_of_84": counters["distance_rgb"] == scene_scale_cases == 84,
        "distance_means_84_of_84": counters["distance_means"] == scene_scale_cases == 84,
        "distance_scales_84_of_84": counters["distance_scales"] == scene_scale_cases == 84,
        "bound_rgb_84_of_84": counters["bound_rgb"] == scene_scale_cases == 84,
        "bound_means_84_of_84": counters["bound_means"] == scene_scale_cases == 84,
        "bound_scales_84_of_84": counters["bound_scales"] == scene_scale_cases == 84,
        "constant_vs_distance_native_21_of_21": native_counts["constant_vs_distance"] == 21,
        "constant_vs_bound_native_21_of_21": native_counts["constant_vs_bound"] == 21,
        "distance_vs_bound_native_21_of_21": native_counts["distance_vs_bound"] == 21,
    }
    payload = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_PROTOCOL_SHA,
            "runner": str(RUNNER.relative_to(ROOT)),
            "runner_sha256": LOCKED_RUNNER_SHA,
            "model": pre["model"],
            "scenes": len(rows),
            "unit_scales": pre["unit_scales"],
            "scene_scale_cases_per_canonicalizer": scene_scale_cases,
            "canonicalizer_scene_scale_evaluations": scene_scale_cases * 2,
            "claim_boundary": pre["claim_boundary"],
        },
        "canonicalizer_checks": counters,
        "native_material_counts": native_counts,
        "effect_sizes": {
            "distance_rgb_rel_l2": stats(distance_rgb),
            "distance_means_rel_l2": stats(distance_means),
            "distance_scales_rel_l2": stats(distance_scales),
            "bound_rgb_rel_l2": stats(bound_rgb),
            "bound_means_rel_l2": stats(bound_means),
            "bound_scales_rel_l2": stats(bound_scales),
            "native_rgb_rel_l2": {k: stats(v) for k, v in native_rgb.items()},
            "factor_ratios": {k: stats(v) for k, v in factor_ratios.items()},
        },
        "checks": checks,
        "all_pass": all(checks.values()),
        "evidence_files": files,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

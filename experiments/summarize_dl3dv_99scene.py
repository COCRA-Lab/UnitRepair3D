#!/usr/bin/env python3
"""Aggregate the prospectively frozen 99-scene DL3DV extension.

The counting unit is explicit: 99 independent physical scenes, two passive unit
scales, and three architectures.  Thus each model has 198 scene-scale cases and
the cross-model table has 594 evaluations per condition, never 594 independent
scenes.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "dl3dv_99scene_manifest.json"
PREREG = ROOT / "experiments" / "dl3dv_99scene_extension_prereg.json"
BASE = ROOT / "results" / "dl3dv_99scene"
OUT = ROOT / "results" / "dl3dv_99scene_summary.json"


def load(path: Path):
    return json.loads(path.read_text())


def dist(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("empty metric distribution")
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def wilson(success: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        raise ValueError("Wilson interval requires positive total")
    p = success / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def fraction(pass_n: int, total: int) -> dict:
    return {
        "pass": pass_n,
        "total": total,
        "fraction": pass_n / total,
        "wilson_95": wilson(pass_n, total),
    }


def validate_scene_rows(rows: list[dict], expected_scenes: set[str], label: str) -> None:
    got = [str(r["scene"]) for r in rows]
    if len(got) != len(expected_scenes) or set(got) != expected_scenes or len(set(got)) != len(got):
        raise RuntimeError(f"{label}: scene set mismatch: {len(got)} rows / {len(set(got))} unique")


def collect_depthsplat(pre: dict, chunks: list[str], expected_scenes: set[str], scales: list[float]) -> dict:
    by_mode: dict[str, list[dict]] = {}
    for mode in ("raw", "compiled"):
        rows = []
        for chunk in chunks:
            path = BASE / "depthsplat" / f"depthsplat_{mode}_{chunk.removesuffix('.torch')}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            x = load(path)
            meta = x["metadata"]
            if meta["chunk"] != chunk or meta["mode"] != mode:
                raise RuntimeError(f"DepthSplat {mode} metadata mismatch in {path}")
            if meta["source_manifest"] != "experiments/dl3dv_99scene_manifest.json":
                raise RuntimeError(f"DepthSplat {mode} wrong manifest in {path}")
            if [float(v) for v in meta["scales"]] != scales:
                raise RuntimeError(f"DepthSplat {mode} wrong scales in {path}")
            rows.extend(x["rows"])
        validate_scene_rows(rows, expected_scenes, f"DepthSplat {mode}")
        by_mode[mode] = rows

    t = pre["models"]["DepthSplat"]
    raw_cases = []
    comp_cases = []
    for row in by_mode["raw"]:
        for scale in scales:
            m = row["scales"][str(scale)]
            raw_cases.append((row["scene"], scale, float(m["mae_mean"])))
    for row in by_mode["compiled"]:
        for scale in scales:
            m = row["scales"][str(scale)]
            comp_cases.append((row["scene"], scale, float(m["mae_mean"])))
    raw_fail = {(s, a) for s, a, v in raw_cases if v > float(t["raw_rgb_failure_mae_gt"])}
    comp_pass = {(s, a) for s, a, v in comp_cases if v < float(t["compiled_rgb_success_mae_lt"])}
    both_raw = sum(all((scene, a) in raw_fail for a in scales) for scene in expected_scenes)
    both_comp = sum(all((scene, a) in comp_pass for a in scales) for scene in expected_scenes)
    return {
        "independent_scenes": len(expected_scenes),
        "scene_scale_cases": len(raw_cases),
        "raw_case_failures": fraction(len(raw_fail), len(raw_cases)),
        "compiled_case_successes": fraction(len(comp_pass), len(comp_cases)),
        "raw_both_scales_scene_failures": fraction(both_raw, len(expected_scenes)),
        "compiled_both_scales_scene_successes": fraction(both_comp, len(expected_scenes)),
        "raw_rgb_mae": dist([v for _, _, v in raw_cases]),
        "compiled_rgb_mae": dist([v for _, _, v in comp_cases]),
    }


def collect_mvsplat(pre: dict, chunks: list[str], expected_scenes: set[str], scales: list[float]) -> dict:
    by_mode: dict[str, list[dict]] = {}
    for mode in ("raw", "compiled"):
        rows = []
        for chunk in chunks:
            path = BASE / "mvsplat" / f"mvsplat_{mode}_{chunk.removesuffix('.torch')}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            x = load(path)
            meta = x["metadata"]
            if meta["chunk"] != chunk or meta["mode"] != mode:
                raise RuntimeError(f"MVSplat {mode} metadata mismatch in {path}")
            if meta["manifest"] != "experiments/dl3dv_99scene_manifest.json":
                raise RuntimeError(f"MVSplat {mode} wrong manifest in {path}")
            if [float(v) for v in meta["scales"]] != scales:
                raise RuntimeError(f"MVSplat {mode} wrong scales in {path}")
            rows.extend(x["rows"])
        validate_scene_rows(rows, expected_scenes, f"MVSplat {mode}")
        by_mode[mode] = rows

    t = pre["models"]["MVSplat"]
    raw_cases = []
    comp_cases = []
    for row in by_mode["raw"]:
        for scale in scales:
            m = row["scales"][str(scale)]
            raw_cases.append((row["scene"], scale, m))
    for row in by_mode["compiled"]:
        for scale in scales:
            m = row["scales"][str(scale)]
            comp_cases.append((row["scene"], scale, m))
    raw_fail = {
        (s, a) for s, a, m in raw_cases
        if float(m["rgb_mae_mean"]) > float(t["raw_rgb_failure_mae_gt"])
    }
    comp_pass = {
        (s, a) for s, a, m in comp_cases
        if float(m["rgb_mae_mean"]) < float(t["compiled_rgb_success_mae_lt"])
        and float(m["depth_rel_l2_after_undo"]) < float(t["compiled_depth_rel_l2_lt"])
        and float(m["means_rel_l2_after_undo"]) < float(t["compiled_means_rel_l2_lt"])
        and float(m["cov_rel_l2_after_undo"]) < float(t["compiled_cov_rel_l2_lt"])
    }
    both_raw = sum(all((scene, a) in raw_fail for a in scales) for scene in expected_scenes)
    both_comp = sum(all((scene, a) in comp_pass for a in scales) for scene in expected_scenes)
    return {
        "independent_scenes": len(expected_scenes),
        "scene_scale_cases": len(raw_cases),
        "raw_case_failures": fraction(len(raw_fail), len(raw_cases)),
        "compiled_case_successes": fraction(len(comp_pass), len(comp_cases)),
        "raw_both_scales_scene_failures": fraction(both_raw, len(expected_scenes)),
        "compiled_both_scales_scene_successes": fraction(both_comp, len(expected_scenes)),
        "raw_rgb_mae": dist([float(m["rgb_mae_mean"]) for _, _, m in raw_cases]),
        "compiled_rgb_mae": dist([float(m["rgb_mae_mean"]) for _, _, m in comp_cases]),
        "compiled_depth_rel_l2": dist([float(m["depth_rel_l2_after_undo"]) for _, _, m in comp_cases]),
        "compiled_means_rel_l2": dist([float(m["means_rel_l2_after_undo"]) for _, _, m in comp_cases]),
        "compiled_cov_rel_l2": dist([float(m["cov_rel_l2_after_undo"]) for _, _, m in comp_cases]),
    }


def collect_f4(pre: dict, chunks: list[str], expected_scenes: set[str], scales: list[float]) -> dict:
    rows = []
    for chunk in chunks:
        path = BASE / "f4splat" / f"f4splat_compiled_{chunk.removesuffix('.torch')}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        x = load(path)
        meta = x["metadata"]
        if meta["chunk"] != chunk or meta["manifest"] != "experiments/dl3dv_99scene_manifest.json":
            raise RuntimeError(f"F4Splat metadata mismatch in {path}")
        if [float(v) for v in meta["scales"]] != scales:
            raise RuntimeError(f"F4Splat wrong scales in {path}")
        rows.extend(x["rows"])
    validate_scene_rows(rows, expected_scenes, "F4Splat")

    raw_cases = []
    comp_cases = []
    raw_render = []
    comp_render = []
    for row in rows:
        for scale in scales:
            key = str(scale)
            checks = row["checks"][key]
            raw_cases.append((row["scene"], scale, bool(checks["raw_scale_failure"] and checks["raw_render_failure"])))
            comp_cases.append((row["scene"], scale, bool(checks["compiled_scale_success"] and checks["compiled_render_success"])))
            raw_render.append(float(row["raw"][key]["render_mae"]))
            comp_render.append(float(row["compiled"][key]["render_mae"]))
    raw_fail = {(s, a) for s, a, passed in raw_cases if passed}
    comp_pass = {(s, a) for s, a, passed in comp_cases if passed}
    both_raw = sum(all((scene, a) in raw_fail for a in scales) for scene in expected_scenes)
    both_comp = sum(all((scene, a) in comp_pass for a in scales) for scene in expected_scenes)
    return {
        "independent_scenes": len(expected_scenes),
        "scene_scale_cases": len(raw_cases),
        "raw_case_failures": fraction(len(raw_fail), len(raw_cases)),
        "compiled_case_successes": fraction(len(comp_pass), len(comp_cases)),
        "raw_both_scales_scene_failures": fraction(both_raw, len(expected_scenes)),
        "compiled_both_scales_scene_successes": fraction(both_comp, len(expected_scenes)),
        "raw_render_mae": dist(raw_render),
        "compiled_render_mae": dist(comp_render),
    }


def main() -> None:
    manifest = load(MANIFEST)
    pre = load(PREREG)
    if pre["manifest_sha256"] != __import__("hashlib").sha256(MANIFEST.read_bytes()).hexdigest():
        raise RuntimeError("99-scene manifest changed after preregistration")
    chunks = [x["file"] for x in manifest["chunks"]]
    expected_scenes = set(str(x) for x in manifest["scene_keys"])
    scales = [float(x) for x in pre["unit_scales"]]
    if len(chunks) != 33 or len(expected_scenes) != 99:
        raise RuntimeError("99-scene manifest cardinality mismatch")

    models = {
        "DepthSplat": collect_depthsplat(pre, chunks, expected_scenes, scales),
        "MVSplat": collect_mvsplat(pre, chunks, expected_scenes, scales),
        "F4Splat": collect_f4(pre, chunks, expected_scenes, scales),
    }
    gate = pre["acceptance_for_strong_main_track_extension"]
    gates = {}
    for name, row in models.items():
        gates[name] = {
            "raw_case_prevalence": row["raw_case_failures"]["fraction"] >= float(gate["minimum_raw_case_failure_fraction_per_model"]),
            "compiled_case_prevalence": row["compiled_case_successes"]["fraction"] >= float(gate["minimum_compiled_case_success_fraction_per_model"]),
            "compiled_scene_prevalence": row["compiled_both_scales_scene_successes"]["fraction"] >= float(gate["minimum_compiled_both_scales_scene_success_fraction_per_model"]),
        }
        gates[name]["all_pass"] = all(gates[name].values())

    aggregate_cases = sum(row["scene_scale_cases"] for row in models.values())
    result = {
        "metadata": {
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "manifest_sha256": __import__("hashlib").sha256(MANIFEST.read_bytes()).hexdigest(),
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": __import__("hashlib").sha256(PREREG.read_bytes()).hexdigest(),
            "independent_physical_scenes": 99,
            "unit_scales": scales,
            "architectures": 3,
            "counting_note": "594 is model x scene x scale evaluations per condition; only 99 physical scenes are independent.",
        },
        "models": models,
        "aggregate": {
            "raw_scene_scale_evaluations": aggregate_cases,
            "compiled_scene_scale_evaluations": aggregate_cases,
            "expected_per_condition": 594,
        },
        "strong_extension_gates": gates,
        "all_complete": aggregate_cases == 594 and all(row["independent_scenes"] == 99 for row in models.values()),
        "all_prevalence_gates_pass": all(x["all_pass"] for x in gates.values()),
    }
    result["all_pass"] = result["all_complete"] and result["all_prevalence_gates_pass"]
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

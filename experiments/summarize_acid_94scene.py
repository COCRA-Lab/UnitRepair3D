#!/usr/bin/env python3
"""Strict aggregate certificate for the frozen 94-scene ACID extension."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "acid_94scene_manifest.json"
PREREG = ROOT / "experiments" / "acid_94scene_unit_prereg.json"
RESULTS = ROOT / "results" / "acid_94scene"
OUT = ROOT / "results" / "acid_94scene_summary.json"
LOCKED_MANIFEST_SHA = "ab7d0605a9c37bdd8b6d06671d0837bcbba79767e2b8207a9fc77022b2a59c7e"
LOCKED_PREREG_SHA = "82afe84978ffa54fef56aa310dde14225592d484632656fe207ac2d8f80cb9cf"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt(p * (1-p)/n + z*z/(4*n*n)) / den
    return [max(0.0, cen-rad), min(1.0, cen+rad)]


def frac(k: int, n: int) -> dict:
    return {"pass": k, "total": n, "fraction": k / n if n else 0.0, "wilson_95": wilson(k, n)}


def qstats(xs: list[float]) -> dict:
    if not xs:
        return {}
    ys = sorted(xs)
    return {
        "min": ys[0],
        "median": statistics.median(ys),
        "max": ys[-1],
        "mean": statistics.fmean(ys),
    }


def path_for(model: str, chunk: str) -> Path:
    stem = chunk.removesuffix(".torch")
    if model == "depthsplat":
        return RESULTS / model / f"depthsplat_combined_{stem}.json"
    if model == "mvsplat":
        return RESULTS / model / f"mvsplat_combined_{stem}.json"
    return RESULTS / model / f"f4splat_compiled_{stem}.json"


def main() -> None:
    if sha256(MANIFEST) != LOCKED_MANIFEST_SHA:
        raise RuntimeError("ACID manifest changed after freeze")
    if sha256(PREREG) != LOCKED_PREREG_SHA:
        raise RuntimeError("ACID preregistration changed after freeze")
    manifest = json.loads(MANIFEST.read_text())
    pre = json.loads(PREREG.read_text())
    expected_scenes = {
        str(row["scene"] if isinstance(row, dict) else row)
        for row in manifest["scenes"]
    }
    if len(expected_scenes) != 94:
        raise RuntimeError(f"expected 94 unique scenes, got {len(expected_scenes)}")
    chunks = [str(x["file"]) for x in manifest["chunks"]]
    scales = [str(float(x)) for x in pre["unit_scales"]]
    if scales != ["0.5", "2.0"]:
        raise RuntimeError(f"unexpected scales: {scales}")

    models: dict[str, dict] = {}
    all_complete = True
    all_scene_sets_exact = True
    all_native_exact = True
    for model in ("depthsplat", "mvsplat", "f4splat"):
        rows = []
        missing = []
        protocol_hashes = set()
        manifest_hashes = set()
        for chunk in chunks:
            p = path_for(model, chunk)
            if not p.exists():
                missing.append(str(p.relative_to(ROOT)))
                continue
            x = json.loads(p.read_text())
            protocol_hashes.add(x.get("metadata", {}).get("preregistration_sha256"))
            manifest_hashes.add(x.get("metadata", {}).get("manifest_sha256"))
            rows.extend(x.get("rows", []))
        seen = [str(r.get("scene")) for r in rows]
        seen_set = set(seen)
        dupes = sorted({s for s in seen if seen.count(s) > 1})
        exact_scene_set = seen_set == expected_scenes and len(seen) == 94 and not dupes
        all_scene_sets_exact &= exact_scene_set
        all_complete &= not missing and exact_scene_set

        raw_pass = comp_pass = 0
        comp_scene_pass = raw_scene_pass = 0
        native_exact = 0
        raw_metric, comp_metric = [], []
        per_scene = []
        for row in rows:
            native = bool(row.get("native_identity_exact", False))
            if model == "f4splat":
                ni = row.get("native_identity", {})
                native = all(float(v) == 0.0 for v in ni.values())
            native_exact += int(native)
            raw_both = True
            comp_both = True
            for s in scales:
                if model == "depthsplat":
                    rv = float(row["raw"][s]["mae_mean"])
                    cv = float(row["compiled"][s]["mae_mean"])
                    rp = rv > float(pre["models"]["DepthSplat-RE10K"]["raw_rgb_failure_mae_gt"])
                    cp = cv < float(pre["models"]["DepthSplat-RE10K"]["compiled_rgb_success_mae_lt"])
                elif model == "mvsplat":
                    rv = float(row["raw"][s]["rgb_mae_mean"])
                    cv = float(row["compiled"][s]["rgb_mae_mean"])
                    rp = rv > float(pre["models"]["MVSplat-RE10K"]["raw_rgb_failure_mae_gt"])
                    cp = cv < float(pre["models"]["MVSplat-RE10K"]["compiled_rgb_success_mae_lt"])
                else:
                    rv = float(row["raw"][s]["render_mae"])
                    cv = float(row["compiled"][s]["render_mae"])
                    checks = row["checks"][s]
                    rp = bool(checks["raw_scale_failure"] and checks["raw_render_failure"])
                    cp = bool(checks["compiled_scale_success"] and checks["compiled_render_success"])
                raw_metric.append(rv); comp_metric.append(cv)
                raw_pass += int(rp); comp_pass += int(cp)
                raw_both &= rp; comp_both &= cp
            raw_scene_pass += int(raw_both); comp_scene_pass += int(comp_both)
            per_scene.append({"scene": row["scene"], "raw_both_scales_fail": raw_both, "compiled_both_scales_pass": comp_both, "native_identity_exact": native})
        n_cases = len(rows) * len(scales)
        native_all = native_exact == len(rows) == 94
        all_native_exact &= native_all
        gate = (
            not missing and exact_scene_set and
            raw_pass / n_cases >= float(pre["acceptance_for_cross_dataset_extension"]["minimum_raw_case_failure_fraction_per_model"]) and
            comp_pass / n_cases >= float(pre["acceptance_for_cross_dataset_extension"]["minimum_compiled_case_success_fraction_per_model"]) and
            comp_scene_pass / len(rows) >= float(pre["acceptance_for_cross_dataset_extension"]["minimum_compiled_both_scales_scene_success_fraction_per_model"]) and
            native_all
        ) if n_cases and rows else False
        models[model] = {
            "files_expected": len(chunks), "files_missing": missing,
            "independent_scenes": len(rows), "expected_independent_scenes": 94,
            "scene_set_exact": exact_scene_set, "duplicate_scenes": dupes,
            "scene_scale_cases": n_cases,
            "raw_case_failures": frac(raw_pass, n_cases),
            "compiled_case_successes": frac(comp_pass, n_cases),
            "raw_both_scales_scene_failures": frac(raw_scene_pass, len(rows)),
            "compiled_both_scales_scene_successes": frac(comp_scene_pass, len(rows)),
            "native_identity_exact_scenes": frac(native_exact, len(rows)),
            "raw_primary_metric": qstats(raw_metric),
            "compiled_primary_metric": qstats(comp_metric),
            "protocol_hashes": sorted(str(x) for x in protocol_hashes),
            "manifest_hashes": sorted(str(x) for x in manifest_hashes),
            "acceptance_pass": gate,
            "per_scene": per_scene,
        }

    result = {
        "metadata": {
            "manifest": str(MANIFEST.relative_to(ROOT)), "manifest_sha256": sha256(MANIFEST),
            "preregistration": str(PREREG.relative_to(ROOT)), "preregistration_sha256": sha256(PREREG),
            "independent_physical_scenes": 94, "unit_scales": [0.5, 2.0], "architectures": 3,
            "counting_note": "564 is model x scene x scale evaluations per condition; only 94 physical scenes are independent.",
            "dataset_claim_boundary": pre["scientific_role"],
        },
        "models": models,
        "aggregate": {
            "raw_scene_scale_evaluations": sum(v["scene_scale_cases"] for v in models.values()),
            "compiled_scene_scale_evaluations": sum(v["scene_scale_cases"] for v in models.values()),
            "expected_per_condition": 94 * 2 * 3,
        },
        "all_complete": all_complete,
        "all_scene_sets_exact": all_scene_sets_exact,
        "all_native_identity_exact": all_native_exact,
    }
    result["all_pass"] = all(v["acceptance_pass"] for v in models.values()) and all_complete and all_scene_sets_exact and all_native_exact
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"all_pass": result["all_pass"], "aggregate": result["aggregate"], "models": {k: {z:v[z] for z in ("independent_scenes","raw_case_failures","compiled_case_successes","compiled_both_scales_scene_successes","native_identity_exact_scenes","acceptance_pass")} for k,v in models.items()}}, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarize the frozen MVSplat real-configuration dose-response study."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "mvsplat_re10k_default_preprocessor_dose_protocol.json"
LOCKED_SHA = "dbf722726514eaec8924bd028c6ba058c5e3f840581c6a59b865e7332bb00edc"
RESULT_DIR = ROOT / "results" / "mvsplat_re10k_default_preprocessor_dose"
OUT = ROOT / "results" / "mvsplat_re10k_default_preprocessor_dose_summary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks


def pearson(x: list[float], y: list[float]) -> float:
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    den = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return 0.0 if den == 0.0 else sum(a * b for a, b in zip(dx, dy)) / den


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(rankdata(x), rankdata(y))


def q(values: list[float], frac: float) -> float:
    xs = sorted(values)
    if not xs:
        return math.nan
    pos = frac * (len(xs) - 1)
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def stats(values: list[float]) -> dict:
    return {
        "min": min(values),
        "q25": q(values, 0.25),
        "median": median(values),
        "q75": q(values, 0.75),
        "max": max(values),
    }


def main() -> None:
    if sha256(PROTOCOL) != LOCKED_SHA:
        raise RuntimeError("dose protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    expected = len(pre["pair_generation"]["pairs"])
    files = [RESULT_DIR / f"pair_{i:02d}.json" for i in range(expected)]
    missing = [str(p.relative_to(ROOT)) for p in files if not p.exists()]
    if missing:
        payload = {
            "status": "INCOMPLETE",
            "metadata": {"protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": LOCKED_SHA},
            "expected_pairs": expected,
            "present_pairs": expected - len(missing),
            "missing": missing,
        }
        OUT.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2))
        raise SystemExit(2)

    rows = [json.loads(p.read_text()) for p in files]
    for i, row in enumerate(rows):
        if row["metadata"]["pair_index"] != i or row["metadata"]["protocol_sha256"] != LOCKED_SHA:
            raise RuntimeError(f"pair artifact identity mismatch: {i}")

    th = pre["thresholds"]
    far_log = math.log(float(th["far_baseline_factor"]))
    near_log = math.log(float(th["near_baseline_factor"]))
    far = [r for r in rows if r["preprocessing"]["abs_log_baseline"] >= far_log]
    near = [r for r in rows if r["preprocessing"]["abs_log_baseline"] <= near_log]

    def raw(r, k): return float(r["mapping_to_official_native"]["repo_default_raw"][k])
    def comp(r, k): return float(r["mapping_to_official_native"]["repo_default_compiled"][k])
    def outer(r, k): return float(r["mapping_to_official_native"]["outer_unit_adapter"][k])

    abs_log = [float(r["preprocessing"]["abs_log_baseline"]) for r in rows]
    raw_geom = [raw(r, "geometry_max_rel_l2") for r in rows]
    raw_rgb = [raw(r, "rgb_mae_to_official_native") for r in rows]
    comp_geom = [comp(r, "geometry_max_rel_l2") for r in rows]
    comp_rgb = [comp(r, "rgb_mae_to_official_native") for r in rows]
    outer_rgb = [outer(r, "rgb_mae_to_official_native") for r in rows]

    far_improvement = [
        raw(r, "geometry_max_rel_l2") / max(comp(r, "geometry_max_rel_l2"), 1e-30)
        for r in far
    ]
    far_raw_material = sum(bool(r["raw_material_rgb"]) for r in far)
    near_raw_nonmaterial = sum(not bool(r["raw_material_rgb"]) for r in near)
    recovery_passes = sum(bool(r["all_recovery_checks_pass"]) for r in rows)
    raw_psnr_delta = [float(r["gt_quality"]["raw_psnr_delta_db"]) for r in rows]
    comp_psnr_delta = [float(r["gt_quality"]["compiled_psnr_delta_db"]) for r in rows]
    raw_ssim_delta = [float(r["gt_quality"]["raw_ssim_delta"]) for r in rows]
    comp_ssim_delta = [float(r["gt_quality"]["compiled_ssim_delta"]) for r in rows]

    checks = {
        "all_36_pairs_present": len(rows) == expected == 36,
        "all_recovery_checks_pass": recovery_passes == expected,
        "far_raw_material_fraction": far_raw_material / len(far) >= float(th["far_raw_material_fraction_ge"]),
        "near_raw_nonmaterial_fraction": near_raw_nonmaterial / len(near) >= float(th["near_raw_nonmaterial_fraction_ge"]),
        "baseline_deviation_predicts_raw_geometry": spearman(abs_log, raw_geom) >= float(th["spearman_abs_log_baseline_vs_raw_geometry_ge"]),
        "far_median_geometry_improvement": median(far_improvement) >= float(th["far_median_geometry_improvement_ge"]),
        "compiled_rgb_all_below_gate": max(comp_rgb) < float(th["compiled_rgb_mae_lt"]),
        "compiled_geometry_all_below_gate": max(comp_geom) < float(th["compiled_geometry_max_rel_l2_lt"]),
        "outer_adapter_all_below_gate": max(outer_rgb) < float(th["outer_adapter_rgb_mae_lt"]),
    }

    payload = {
        "status": "PASS" if all(checks.values()) else "MIXED",
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_SHA,
            "pairs": len(rows),
            "independent_sequences": len({r["metadata"]["scene"] for r in rows}),
            "claim_boundary": pre["claim_boundary"],
        },
        "groups": {
            "far": {
                "definition": f"abs(log baseline) >= log({th['far_baseline_factor']})",
                "pairs": len(far),
                "raw_material_rgb": far_raw_material,
                "raw_material_fraction": far_raw_material / len(far),
                "geometry_improvement": stats(far_improvement),
            },
            "near": {
                "definition": f"abs(log baseline) <= log({th['near_baseline_factor']})",
                "pairs": len(near),
                "raw_nonmaterial_rgb": near_raw_nonmaterial,
                "raw_nonmaterial_fraction": near_raw_nonmaterial / len(near),
            },
        },
        "dose_response": {
            "spearman_abs_log_baseline_vs_raw_geometry_max": spearman(abs_log, raw_geom),
            "spearman_abs_log_baseline_vs_raw_rgb_mae": spearman(abs_log, raw_rgb),
        },
        "mapping_metrics": {
            "raw_rgb_mae": stats(raw_rgb),
            "raw_geometry_max_rel_l2": stats(raw_geom),
            "compiled_rgb_mae": stats(comp_rgb),
            "compiled_geometry_max_rel_l2": stats(comp_geom),
            "outer_adapter_rgb_mae": stats(outer_rgb),
        },
        "gt_quality_deltas": {
            "raw_psnr_delta_db": stats(raw_psnr_delta),
            "compiled_psnr_delta_db": stats(comp_psnr_delta),
            "raw_ssim_delta": stats(raw_ssim_delta),
            "compiled_ssim_delta": stats(comp_ssim_delta),
            "interpretation": "descriptive only; no monotonic reconstruction-quality improvement claim",
        },
        "checks": checks,
        "rows": [
            {
                "pair_index": r["metadata"]["pair_index"],
                "scene": r["metadata"]["scene"],
                "context": r["metadata"]["context"],
                "target": r["metadata"]["target"],
                "baseline": r["preprocessing"]["baseline_official_units"],
                "abs_log_baseline": r["preprocessing"]["abs_log_baseline"],
                "raw_rgb_mae": raw(r, "rgb_mae_to_official_native"),
                "raw_geometry_max": raw(r, "geometry_max_rel_l2"),
                "compiled_rgb_mae": comp(r, "rgb_mae_to_official_native"),
                "compiled_geometry_max": comp(r, "geometry_max_rel_l2"),
                "outer_rgb_mae": outer(r, "rgb_mae_to_official_native"),
                "raw_material_rgb": r["raw_material_rgb"],
                "all_recovery_checks_pass": r["all_recovery_checks_pass"],
            }
            for r in rows
        ],
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("status", "metadata", "groups", "dose_response", "mapping_metrics", "gt_quality_deltas", "checks")}, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

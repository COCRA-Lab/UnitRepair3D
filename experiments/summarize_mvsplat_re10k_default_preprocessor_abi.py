#!/usr/bin/env python3
"""Summarize the frozen two-scene natural MVSplat configuration-ABI study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "mvsplat_re10k_default_preprocessor_abi_protocol.json"
LOCKED_SHA = "f02bdeebc3ecbd59790a6bd15fda6fe1e49d7ef6f62fc0761d8c91a36d52ae9d"
OUT = ROOT / "results" / "mvsplat_re10k_default_preprocessor_abi_summary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if sha256(PROTOCOL) != LOCKED_SHA:
        raise RuntimeError("natural config protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    rows = []
    for i in range(2):
        p = ROOT / "results" / f"mvsplat_re10k_default_preprocessor_abi_scene{i}.json"
        d = json.loads(p.read_text())
        if d["metadata"]["protocol_sha256"] != LOCKED_SHA:
            raise RuntimeError(f"result protocol mismatch: {p}")
        rows.append(d)

    raw_material = sum(bool(r["checks"]["repo_default_materially_changes_native_mapping"]) for r in rows)
    compiled = sum(bool(r["checks"]["compiled_recovers_native_mapping"]) for r in rows)
    ratio = sum(bool(r["checks"]["baseline_ratio_matches_unit_state"]) for r in rows)
    raw_rgb = [r["mapping_to_official_native"]["repo_default_raw"]["rgb_mae_to_official_native"] for r in rows]
    comp_rgb = [r["mapping_to_official_native"]["repo_default_compiled"]["rgb_mae_to_official_native"] for r in rows]
    raw_geom = [max(
        r["mapping_to_official_native"]["repo_default_raw"]["depth_rel_l2_to_official_unit"],
        r["mapping_to_official_native"]["repo_default_raw"]["means_rel_l2_to_official_unit"],
        r["mapping_to_official_native"]["repo_default_raw"]["cov_rel_l2_to_official_unit"],
    ) for r in rows]
    comp_geom = [max(
        r["mapping_to_official_native"]["repo_default_compiled"]["depth_rel_l2_to_official_unit"],
        r["mapping_to_official_native"]["repo_default_compiled"]["means_rel_l2_to_official_unit"],
        r["mapping_to_official_native"]["repo_default_compiled"]["cov_rel_l2_to_official_unit"],
    ) for r in rows]

    payload = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_SHA,
            "independent_real_re10k_sequences": 2,
            "upstream_default_config": pre["upstream_configuration_provenance"]["dataset_default"],
            "official_experiment_config": pre["upstream_configuration_provenance"]["official_released_experiment"],
            "upstream_dataset_implementation": pre["upstream_configuration_provenance"]["implementation"],
            "claim_boundary": pre["claim_boundary"],
        },
        "mixed_confirmatory_outcome": {
            "unit_ratio_matches_baseline": ratio,
            "repo_default_material_raw_rgb": raw_material,
            "compiled_mapping_recovery": compiled,
            "total": 2,
            "raw_material_gate_is_not_universal": raw_material != 2,
        },
        "continuous_mapping": {
            "baselines": [r["preprocessing"]["context_baseline_official_units"] for r in rows],
            "raw_rgb_mae": raw_rgb,
            "compiled_rgb_mae": comp_rgb,
            "raw_geometry_max_rel_l2": raw_geom,
            "compiled_geometry_max_rel_l2": comp_geom,
            "raw_to_compiled_geometry_improvement": [a / max(b, 1e-30) for a, b in zip(raw_geom, comp_geom)],
        },
        "gt_quality": {
            "raw_psnr_delta_db": [r["gt_quality"]["raw_minus_official_psnr"] for r in rows],
            "compiled_psnr_delta_db": [r["gt_quality"]["compiled_minus_official_psnr"] for r in rows],
            "raw_ssim_delta": [r["gt_quality"]["raw_minus_official_ssim"] for r in rows],
            "compiled_ssim_delta": [r["gt_quality"]["compiled_minus_official_ssim"] for r in rows],
            "monotonic_quality_improvement_claim_supported": False,
            "interpretation": "the target claim is released-checkpoint physical/mapping compatibility, not monotonic GT quality improvement",
        },
        "rows": [
            {
                "scene": r["metadata"]["scene"],
                "baseline": r["preprocessing"]["context_baseline_official_units"],
                "raw_rgb_mae": r["mapping_to_official_native"]["repo_default_raw"]["rgb_mae_to_official_native"],
                "compiled_rgb_mae": r["mapping_to_official_native"]["repo_default_compiled"]["rgb_mae_to_official_native"],
                "raw_material": r["checks"]["repo_default_materially_changes_native_mapping"],
                "compiled_recovers": r["checks"]["compiled_recovers_native_mapping"],
                "raw_psnr_delta_db": r["gt_quality"]["raw_minus_official_psnr"],
                "raw_ssim_delta": r["gt_quality"]["raw_minus_official_ssim"],
            }
            for r in rows
        ],
        "all_integrity_checks_pass": ratio == 2 and compiled == 2 and raw_material == 1,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["all_integrity_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

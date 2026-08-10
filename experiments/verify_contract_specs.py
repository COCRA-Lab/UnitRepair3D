#!/usr/bin/env python3
"""Machine-check the declarative UnitRepair contract-spec layer."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract_spec import compile_contract_spec  # noqa: E402
from src.unit_repair import select_contracts_for_groups, synthesize_plan  # noqa: E402
SPEC_DIR = ROOT / "specs"
OUT = ROOT / "results" / "contract_spec_summary.json"


def walk_keys(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield path + (str(k),), v
            yield from walk_keys(v, path + (str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk_keys(v, path + (str(i),))


def main() -> None:
    raw_specs = {
        name: json.loads((SPEC_DIR / f"{name}.json").read_text())
        for name in ("depthsplat", "mvsplat", "f4splat", "instant_nurec")
    }
    forbidden = []
    for model, raw in raw_specs.items():
        for path, _ in walk_keys(raw):
            key = path[-1]
            if key in {"exponent", "power_of_a", "repair_factor", "scale_factor"}:
                forbidden.append({"model": model, "path": "/".join(path)})

    ds = compile_contract_spec(SPEC_DIR / "depthsplat.json")
    f4 = compile_contract_spec(SPEC_DIR / "f4splat.json")
    inu = compile_contract_spec(SPEC_DIR / "instant_nurec.json")
    mv32 = compile_contract_spec(
        SPEC_DIR / "mvsplat.json",
        model=SimpleNamespace(cfg=SimpleNamespace(depth_unet_feat_dim=32, gaussians_per_pixel=1)),
    )
    mv48 = compile_contract_spec(
        SPEC_DIR / "mvsplat.json",
        model=SimpleNamespace(cfg=SimpleNamespace(depth_unet_feat_dim=48, gaussians_per_pixel=3)),
    )

    ds_plan = synthesize_plan(ds.module_contracts, ds.literal_contracts, source="spec-verifier")
    mv_plan = synthesize_plan(mv32.module_contracts, mv32.literal_contracts, source="spec-verifier")
    f4_selected = select_contracts_for_groups(("f4splat_gaussian_size",), f4.module_contracts)
    f4_plan = synthesize_plan(f4_selected, f4.literal_contracts, source="spec-verifier")
    inu_plan = synthesize_plan(
        inu.module_contracts,
        inu.literal_contracts,
        scalar_attribute_contracts=inu.scalar_attribute_contracts,
        source="spec-verifier",
    )

    mv32_in = mv32.module_contracts[0].input_ports[0].rules[0]
    mv32_out = mv32.module_contracts[1].output_rules[0]
    mv48_in = mv48.module_contracts[0].input_ports[0].rules[0]
    mv48_out = mv48.module_contracts[1].output_rules[0]

    result = {
        "spec_files": [str((SPEC_DIR / f"{name}.json").relative_to(ROOT)) for name in raw_specs],
        "forbidden_compiled_factor_keys": forbidden,
        "specs_store_no_explicit_compiled_exponents_or_factors": not forbidden,
        "derived_types": {
            "DepthSplat": dict(ds.derived_exponents),
            "MVSplat": dict(mv32.derived_exponents),
            "F4Splat": dict(f4.derived_exponents),
            "InstantNuRec": dict(inu.derived_exponents),
        },
        "dynamic_mvsplat_resolution": {
            "cfg32_gpp1": {"input_slice": [mv32_in.start, mv32_in.stop], "output_slice": [mv32_out.start, mv32_out.stop]},
            "cfg48_gpp3": {"input_slice": [mv48_in.start, mv48_in.stop], "output_slice": [mv48_out.start, mv48_out.stop]},
            "moves_with_model_attributes": (
                (mv32_in.start, mv32_in.stop, mv32_out.start, mv32_out.stop) == (35, 36, 0, 1)
                and (mv48_in.start, mv48_in.stop, mv48_out.start, mv48_out.stop) == (51, 52, 0, 3)
            ),
        },
        "compiled_plan_counts": {
            "DepthSplat": ds_plan.conversion_count,
            "MVSplat": mv_plan.conversion_count,
            "F4Splat_repair_group_only": f4_plan.conversion_count,
            "InstantNuRec_explicit_carrier": inu_plan.conversion_count,
        },
        "native_identity_certificates": {
            "DepthSplat": ds_plan.identity_certificate(),
            "MVSplat": mv_plan.identity_certificate(),
            "F4Splat": f4_plan.identity_certificate(),
            "InstantNuRec": inu_plan.identity_certificate(),
        },
        "repair_groups": {
            "DepthSplat": [c.repair_group for c in ds.module_contracts],
            "MVSplat": [c.repair_group for c in mv32.module_contracts],
            "F4Splat": [c.repair_group for c in f4.module_contracts],
            "InstantNuRec_scalar": [c.repair_group for c in inu.scalar_attribute_contracts],
        },
    }
    result["all_pass"] = (
        result["specs_store_no_explicit_compiled_exponents_or_factors"]
        and result["dynamic_mvsplat_resolution"]["moves_with_model_attributes"]
        and result["compiled_plan_counts"] == {
            "DepthSplat": 6,
            "MVSplat": 3,
            "F4Splat_repair_group_only": 1,
            "InstantNuRec_explicit_carrier": 1,
        }
        and all(x["exact_identity_by_construction"] for x in result["native_identity_certificates"].values())
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

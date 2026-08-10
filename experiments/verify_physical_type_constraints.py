#!/usr/bin/env python3
"""Emit a machine-readable certificate for executable L^k type derivation.

The certificate separates three facts:
1. symbolic physical constraints are consistent and fully resolve the exponents
   used by the supported reconstruction contracts;
2. the live contract constructors consume those derived exponents rather than
   duplicated numeric literals;
3. fail-closed controls leave unanchored systems unresolved and reject
   contradictory anchors.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract_spec import compile_contract_spec  # noqa: E402
from src.physical_type_graph import PhysicalTypeGraph  # noqa: E402
from src.reconstruction_contracts import depthsplat_contracts, f4splat_contracts, mvsplat_contracts  # noqa: E402
from src.reconstruction_type_constraints import (  # noqa: E402
    depthsplat_physical_types,
    f4splat_physical_types,
    mvsplat_physical_types,
)

OUT = ROOT / "results" / "physical_type_constraint_summary.json"


def main() -> None:
    ds = depthsplat_physical_types()
    mv = mvsplat_physical_types()
    f4 = f4splat_physical_types()
    instant = compile_contract_spec(ROOT / "specs" / "instant_nurec.json")

    ds_contracts, ds_literals = depthsplat_contracts(object())
    mv_encoder = SimpleNamespace(cfg=SimpleNamespace(depth_unet_feat_dim=32, gaussians_per_pixel=1))
    mv_contracts, mv_literals = mvsplat_contracts(mv_encoder)
    f4_contracts, f4_literals = f4splat_contracts(object())

    live_matches = {
        "DepthSplat": {
            "coarse_inverse_depth": ds_contracts[0].input_ports[0].rules[0].exponent == ds["inverse_depth"],
            "inverse_depth_residual": ds_contracts[0].output_rules[0].exponent == ds["inverse_depth_residual"],
            "metric_depth": ds_contracts[1].input_ports[0].rules[0].exponent == ds["metric_depth"],
            "gaussian_covariance": ds_contracts[2].output_attributes[0].exponent == ds["gaussian_covariance"],
            "gaussian_scale": ds_contracts[2].output_attributes[1].exponent == ds["gaussian_scale"],
            "projective_min_z": ds_literals[0].exponent == ds["projective_min_z"],
        },
        "MVSplat": {
            "coarse_disparity": mv_contracts[0].input_ports[0].rules[0].exponent == mv["coarse_disparity"],
            "delta_disparity": mv_contracts[1].output_rules[0].exponent == mv["delta_disparity"],
            "projective_min_z": mv_literals[0].exponent == mv["projective_min_z"],
        },
        "F4Splat": {
            "gaussian_mean": f4_contracts[0].output_paths[0].exponent == f4["gaussian_mean"],
            "gaussian_scale": f4_contracts[1].output_paths[0].exponent == f4["gaussian_scale"],
            "no_dimensionful_literal": not f4_literals,
        },
        "InstantNuRec": {
            "single_scalar_carrier": len(instant.scalar_attribute_contracts) == 1,
            "scene_rescale": instant.scalar_attribute_contracts[0].exponent == instant.derived_exponents["inverse_world_length"] == -1,
        },
    }

    unanchored = PhysicalTypeGraph()
    unanchored.multiply("area", "width", "height")
    unresolved = unanchored.solve()

    contradiction = PhysicalTypeGraph()
    contradiction.anchor("depth", 1)
    contradiction.inverse("inverse_depth", "depth")
    contradiction.anchor("inverse_depth", 0)
    contradicted = contradiction.solve()

    result = {
        "derived_exponents": {
            "DepthSplat": ds,
            "MVSplat": mv,
            "F4Splat": f4,
            "InstantNuRec": dict(instant.derived_exponents),
        },
        "live_contracts_match_derived_exponents": live_matches,
        "all_live_contracts_match": all(
            passed for model in live_matches.values() for passed in model.values()
        ),
        "fail_closed_controls": {
            "unanchored_component_consistent_but_unresolved": unresolved.consistent and not unresolved.fully_resolved,
            "unanchored_exponents": dict(unresolved.exponents),
            "contradictory_type_system_rejected": not contradicted.consistent,
            "contradictions": list(contradicted.contradictions),
        },
    }
    result["all_pass"] = (
        result["all_live_contracts_match"]
        and result["fail_closed_controls"]["unanchored_component_consistent_but_unresolved"]
        and result["fail_closed_controls"]["contradictory_type_system_rejected"]
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

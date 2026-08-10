import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.contract_spec import compile_contract_spec, derive_contract_spec_types

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "specs"


def test_depthsplat_declarative_spec_compiles_without_model_specific_python():
    compiled = compile_contract_spec(SPEC / "depthsplat.json")
    assert compiled.derived_exponents["inverse_depth_residual"] == -1
    assert compiled.derived_exponents["gaussian_covariance"] == 2
    assert [c.repair_group for c in compiled.module_contracts] == [
        "depthsplat_inverse_depth_refiner",
        "depthsplat_gaussian_regressor",
        "depthsplat_gaussian_size",
    ]
    assert compiled.literal_contracts[0].exponent == 1


def test_mvsplat_dynamic_channel_locations_resolve_from_model_attributes():
    model = SimpleNamespace(cfg=SimpleNamespace(depth_unet_feat_dim=48, gaussians_per_pixel=3))
    compiled = compile_contract_spec(SPEC / "mvsplat.json", model=model)
    disparity = compiled.module_contracts[0].input_ports[0].rules[0]
    delta = compiled.module_contracts[1].output_rules[0]
    assert (disparity.start, disparity.stop, disparity.exponent) == (51, 52, -1)
    assert (delta.start, delta.stop, delta.exponent) == (0, 3, -1)


def test_f4splat_structured_wildcard_output_path_is_declarative():
    compiled = compile_contract_spec(SPEC / "f4splat.json")
    means, scales = compiled.module_contracts
    assert means.output_paths[0].path == (0, "*", "means")
    assert means.output_paths[0].exponent == 1
    assert scales.output_paths[0].path == (0, "*", "scales")
    assert scales.output_paths[0].exponent == 1


def test_type_only_derivation_does_not_need_model_for_dynamic_mvsplat_slices():
    types = derive_contract_spec_types(SPEC / "mvsplat.json")
    assert types["coarse_disparity"] == -1
    assert types["delta_disparity"] == -1


def test_dynamic_integer_expression_fails_closed_without_model():
    with pytest.raises(ValueError, match="requires a model instance"):
        compile_contract_spec(SPEC / "mvsplat.json")


def test_contradictory_declarative_types_fail_closed():
    spec = {
        "name": "bad",
        "physical_types": {
            "anchors": {"x": 1, "y": 0},
            "constraints": [{"op": "equal", "a": "x", "b": "y"}],
        },
        "module_contracts": [],
    }
    with pytest.raises(ValueError, match="contradictory physical type graph"):
        derive_contract_spec_types(spec)


def test_scalar_attribute_carrier_is_derived_declaratively():
    spec = {
        "name": "explicit-carrier",
        "physical_types": {
            "anchors": {"world_length": 1},
            "constraints": [
                {"op": "inverse", "out": "inverse_length", "x": "world_length"},
            ],
        },
        "module_contracts": [],
        "scalar_attribute_contracts": [{
            "name": "scene unit carrier",
            "module_path": "core",
            "attribute": "scene_rescale",
            "type": "inverse_length",
            "repair_group": "carrier",
        }],
    }
    compiled = compile_contract_spec(spec)
    assert compiled.derived_exponents["inverse_length"] == -1
    assert len(compiled.scalar_attribute_contracts) == 1
    carrier = compiled.scalar_attribute_contracts[0]
    assert carrier.module_path == "core"
    assert carrier.attribute == "scene_rescale"
    assert carrier.exponent == -1
    assert carrier.repair_group == "carrier"


def test_unknown_type_name_in_port_is_rejected():
    spec = {
        "name": "bad-port",
        "physical_types": {"anchors": {"x": 1}},
        "module_contracts": [{
            "name": "bad",
            "module_path": "m",
            "output_rules": [{"type": "missing"}],
        }],
    }
    with pytest.raises(KeyError, match="unknown physical type"):
        compile_contract_spec(spec)

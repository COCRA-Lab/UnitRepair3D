from types import SimpleNamespace

from src.reconstruction_contracts import depthsplat_contracts, f4splat_contracts, mvsplat_contracts
from src.reconstruction_type_constraints import (
    depthsplat_physical_types,
    f4splat_physical_types,
    mvsplat_physical_types,
)


def test_depthsplat_constraint_graph_derives_contract_exponents():
    t = depthsplat_physical_types()
    assert t["world_length"] == 1
    assert t["metric_depth"] == 1
    assert t["inverse_depth"] == -1
    assert t["inverse_depth_residual"] == -1
    assert t["gaussian_scale"] == 1
    assert t["gaussian_covariance"] == 2
    assert t["projective_min_z"] == 1

    modules, literals = depthsplat_contracts(object())
    assert modules[0].input_ports[0].rules[0].exponent == t["inverse_depth"]
    assert modules[0].output_rules[0].exponent == t["inverse_depth_residual"]
    assert modules[1].input_ports[0].rules[0].exponent == t["metric_depth"]
    assert modules[2].output_attributes[0].exponent == t["gaussian_covariance"]
    assert literals[0].exponent == t["projective_min_z"]


def test_mvsplat_constraint_graph_derives_contract_exponents():
    t = mvsplat_physical_types()
    assert t["metric_depth"] == 1
    assert t["coarse_disparity"] == -1
    assert t["delta_disparity"] == -1
    assert t["refined_disparity"] == -1
    assert t["projective_min_z"] == 1

    encoder = SimpleNamespace(cfg=SimpleNamespace(depth_unet_feat_dim=32, gaussians_per_pixel=1))
    modules, literals = mvsplat_contracts(encoder)
    assert modules[0].input_ports[0].rules[0].exponent == t["coarse_disparity"]
    assert modules[1].output_rules[0].exponent == t["delta_disparity"]
    assert literals[0].exponent == t["projective_min_z"]


def test_f4splat_constraint_graph_derives_world_length_ports():
    t = f4splat_physical_types()
    assert t["gaussian_mean"] == 1
    assert t["gaussian_scale"] == 1
    modules, literals = f4splat_contracts(object())
    assert not literals
    assert modules[0].output_paths[0].exponent == t["gaussian_mean"]
    assert modules[1].output_paths[0].exponent == t["gaussian_scale"]

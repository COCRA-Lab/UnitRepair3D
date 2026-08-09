import torch

from src.unit_equivariance import LengthGauge, relative_unit_gap


def test_length_exponents_canonicalize_equivalent_world_units():
    s = 7.0
    gauge_ref = LengthGauge(torch.tensor([1.0]))
    gauge_scaled = LengthGauge(torch.tensor([s]))

    depth = torch.tensor([[2.0, 5.0]])
    inv_depth = 1.0 / depth
    covariance = torch.eye(3)[None] * 0.4

    assert torch.allclose(
        gauge_ref.canonicalize(depth, +1),
        gauge_scaled.canonicalize(depth * s, +1),
    )
    assert torch.allclose(
        gauge_ref.canonicalize(inv_depth, -1),
        gauge_scaled.canonicalize(inv_depth / s, -1),
    )
    assert torch.allclose(
        gauge_ref.canonicalize(covariance, +2),
        gauge_scaled.canonicalize(covariance * s**2, +2),
    )


def test_scale_carrier_recovers_global_unit_factor_across_views():
    near = torch.tensor([[1.5, 1.5, 1.5], [0.15, 0.15, 0.15]])
    gauge = LengthGauge.from_scale_carrier(near, 0.5, reduce_dims=(1,))
    assert torch.allclose(gauge.factor, torch.tensor([3.0, 0.3]))


def test_dimensionless_quantity_is_unchanged():
    gauge = LengthGauge(torch.tensor([9.0]))
    rgb = torch.rand(1, 3, 8, 8)
    assert torch.equal(gauge.canonicalize(rgb, 0), rgb)
    assert torch.equal(gauge.restore(rgb, 0), rgb)


def test_restore_is_inverse_of_canonicalize():
    gauge = LengthGauge(torch.tensor([0.25, 4.0]))
    x = torch.rand(2, 5, 3)
    for exponent in (-2, -1, 0, 1, 2):
        y = gauge.canonicalize(x, exponent)
        assert torch.allclose(gauge.restore(y, exponent), x, atol=1e-7, rtol=1e-6)


def test_relative_unit_gap_zero_for_equal_values():
    x = torch.randn(10, 3)
    assert float(relative_unit_gap(x, x)) == 0.0

import torch
from src.unit_gauge import (
    camera_rms_length_unit,
    dimensionless_ratio,
    from_reference_units,
    inverse_length_unit_ratio,
    retrofit_unary_map,
    to_reference_units,
)


def test_inverse_length_ratio_scales_as_inverse_length():
    near = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    far = torch.tensor([[200.0, 200.0]], dtype=torch.float64)
    for s in (0.3, 0.8, 1.25, 3.0):
        a = inverse_length_unit_ratio(near * s, far * s, 0.5, 200.0)
        torch.testing.assert_close(a, torch.full_like(a, 1.0 / s), rtol=1e-12, atol=1e-12)


def test_reference_roundtrip_for_physical_exponents():
    torch.manual_seed(0)
    a = 1.7
    for k in (-1, 0, 1, 2):
        x = torch.randn(7, dtype=torch.float64)
        y = from_reference_units(to_reference_units(x, a, k), a, k)
        torch.testing.assert_close(y, x)


def test_camera_rms_unit_sim3_law():
    torch.manual_seed(1)
    c2w = torch.eye(4, dtype=torch.float64).repeat(1, 6, 1, 1)
    c2w[..., :3, 3] = torch.randn(1, 6, 3, dtype=torch.float64)
    q = camera_rms_length_unit(c2w)
    s = 4.3
    # Any common translation disappears under centering. Rotation preserves norm.
    th = torch.tensor(0.63, dtype=torch.float64)
    c, sn = torch.cos(th), torch.sin(th)
    r = torch.tensor([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    out = c2w.clone()
    out[..., :3, :3] = r @ c2w[..., :3, :3]
    out[..., :3, 3] = s * (r @ c2w[..., :3, 3].unsqueeze(-1)).squeeze(-1) + torch.tensor([9.0, -2.0, 3.0])
    torch.testing.assert_close(camera_rms_length_unit(out), q * s)


def test_dimensionless_ratio_is_unit_invariant():
    x = torch.tensor([2.0, 5.0], dtype=torch.float64)
    u = torch.tensor(3.0, dtype=torch.float64)
    for k in (-1, 1, 2):
        pi = dimensionless_ratio(x, u, k)
        s = 2.7
        pi_scaled = dimensionless_ratio(x * s**k, u * s, k)
        torch.testing.assert_close(pi_scaled, pi)


def test_retrofit_unary_map_is_exact_native_identity():
    # Deliberately biased/non-homogeneous so the theorem cannot be explained by
    # an accidentally scale-equivariant base function.
    def learned_map(z):
        return torch.tanh(1.7 * z + 0.31) + 0.23

    x = torch.linspace(-2.0, 2.0, 17, dtype=torch.float64)
    repaired = retrofit_unary_map(learned_map, x, 1.0, -1, -1)
    torch.testing.assert_close(repaired, learned_map(x), rtol=0.0, atol=0.0)


def test_retrofit_unary_map_enforces_unit_equivariance_for_arbitrary_map():
    def learned_map(z):
        return torch.sin(0.7 * z + 0.4) + z.square() - 0.2

    x = torch.linspace(0.2, 1.7, 19, dtype=torch.float64)
    k_in, k_out = -1, 2
    y = retrofit_unary_map(learned_map, x, 1.0, k_in, k_out)
    for s in (0.3, 0.8, 1.25, 3.0):
        # a is inverse-length, hence a_s=1/s under a passive length-unit change.
        x_s = x * s**k_in
        y_s = retrofit_unary_map(learned_map, x_s, 1.0 / s, k_in, k_out)
        torch.testing.assert_close(y_s, y * s**k_out, rtol=1e-12, atol=1e-12)

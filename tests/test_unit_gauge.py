import torch
from src.unit_gauge import (
    camera_rms_length_unit,
    dimensionless_ratio,
    from_reference_units,
    inverse_length_unit_ratio,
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

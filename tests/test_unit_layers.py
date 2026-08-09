import torch
from torch import nn
from src.unit_layers import UnitEquivariantMap, UnitEquivariantResidual, nondimensionalize_channels


class MixedCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 7), nn.GELU(), nn.Linear(7, 1))
    def forward(self, x, q):
        return self.net(torch.cat([x, q], dim=-1))


def test_arbitrary_biased_network_becomes_exactly_units_equivariant():
    torch.manual_seed(4)
    core = MixedCore().double()
    # first input is length, second is dimensionless; output is inverse length
    f = UnitEquivariantMap(core, input_exponents=[1, 0], output_exponent=-1)
    x = torch.randn(8, 1, dtype=torch.float64)
    q = torch.randn(8, 1, dtype=torch.float64)
    u = 2.3
    y = f(u, x, q)
    for s in (0.01, 0.3, 1.25, 100.0):
        ys = f(u * s, x * s, q)
        torch.testing.assert_close(ys, y / s, rtol=1e-11, atol=1e-11)


def test_unit_equivariant_metric_residual():
    torch.manual_seed(5)
    core = MixedCore().double()
    # learned residual has L^1 and is added to a metric-depth base.
    f = UnitEquivariantResidual(core, input_exponents=[1, 0], exponent=1)
    base = torch.randn(6, 1, dtype=torch.float64)
    depth_feature = torch.randn(6, 1, dtype=torch.float64)
    q = torch.randn(6, 1, dtype=torch.float64)
    u = 1.7
    y = f(base, u, depth_feature, q)
    for s in (0.1, 2.0, 17.0):
        ys = f(base * s, u * s, depth_feature * s, q)
        torch.testing.assert_close(ys, y * s, rtol=1e-11, atol=1e-11)


def test_mixed_channels_become_unit_invariant():
    x = torch.tensor([[[2.0], [5.0], [7.0]]], dtype=torch.float64)  # [B,C,N]
    # feature L0, metric depth L1, inverse depth L-1
    pi = nondimensionalize_channels(x, 2.0, [0, 1, -1])
    s = 13.0
    xs = x.clone(); xs[:, 1] *= s; xs[:, 2] /= s
    pis = nondimensionalize_channels(xs, 2.0 * s, [0, 1, -1])
    torch.testing.assert_close(pis, pi)

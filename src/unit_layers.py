"""Training-time building blocks for exact length-unit equivariance.

The modules here implement the one-base-dimension construction

    y = u^m F(x_1 / u^{k_1}, ..., x_n / u^{k_n}),

where ``u`` is a positive scene length unit, ``k_i`` are input length
exponents, ``m`` is the output exponent, and ``F`` is an arbitrary neural map.
No restriction is imposed on F because it only sees dimensionless numbers.
"""
from __future__ import annotations
from collections.abc import Sequence
import torch
from torch import Tensor, nn


def _unit_like(unit: Tensor | float, x: Tensor) -> Tensor:
    u = torch.as_tensor(unit, dtype=x.dtype, device=x.device)
    if torch.any(u <= 0):
        raise ValueError("length unit must be positive")
    return u


def nondimensionalize(x: Tensor, unit: Tensor | float, exponent: int) -> Tensor:
    """Return x/u^k for a quantity with length exponent k."""
    u = _unit_like(unit, x)
    return x / u.pow(exponent)


def rehomogenize(x: Tensor, unit: Tensor | float, exponent: int) -> Tensor:
    """Return u^k x, assigning length exponent k to a dimensionless output."""
    u = _unit_like(unit, x)
    return x * u.pow(exponent)


class UnitEquivariantMap(nn.Module):
    """Wrap an arbitrary learned map in exact unit-equivariant bookkeeping.

    The wrapped ``core`` receives one tensor argument per input. Each input is
    nondimensionalized according to its declared length exponent. The core's
    output is interpreted as dimensionless and rehomogenized to
    ``output_exponent``.
    """
    def __init__(self, core: nn.Module, input_exponents: Sequence[int], output_exponent: int):
        super().__init__()
        self.core = core
        self.input_exponents = tuple(int(k) for k in input_exponents)
        self.output_exponent = int(output_exponent)

    def forward(self, unit: Tensor | float, *inputs: Tensor) -> Tensor:
        if len(inputs) != len(self.input_exponents):
            raise ValueError(f"expected {len(self.input_exponents)} inputs, got {len(inputs)}")
        pis = [nondimensionalize(x, unit, k) for x, k in zip(inputs, self.input_exponents)]
        out = self.core(*pis)
        return rehomogenize(out, unit, self.output_exponent)


class UnitEquivariantResidual(nn.Module):
    """Add a learned residual to a base quantity without violating units.

    ``base`` has exponent ``k``. The arbitrary core predicts a dimensionless
    residual coefficient from dimensionless inputs; it is multiplied by u^k
    before addition. Thus both summands have the same physical dimension.
    """
    def __init__(self, core: nn.Module, input_exponents: Sequence[int], exponent: int):
        super().__init__()
        self.residual = UnitEquivariantMap(core, input_exponents, exponent)
        self.exponent = int(exponent)

    def forward(self, base: Tensor, unit: Tensor | float, *inputs: Tensor) -> Tensor:
        return base + self.residual(unit, *inputs)


def nondimensionalize_channels(
    x: Tensor,
    unit: Tensor | float,
    channel_exponents: Sequence[int],
    channel_dim: int = 1,
) -> Tensor:
    """Nondimensionalize mixed physical channels before a generic CNN/MLP.

    ``channel_exponents[c]`` declares the length exponent of channel c. This is
    convenient for tensors such as [RGB(L^0), feature(L^0), depth(L^1)].
    """
    channel_dim = channel_dim % x.ndim
    if x.shape[channel_dim] != len(channel_exponents):
        raise ValueError("number of channel exponents must match channel dimension")
    u = _unit_like(unit, x)
    shape = [1] * x.ndim
    shape[channel_dim] = len(channel_exponents)
    exps = torch.tensor(channel_exponents, dtype=x.dtype, device=x.device).reshape(shape)
    # scalar u is the common scene unit in the current implementation.
    if u.ndim != 0:
        raise ValueError("nondimensionalize_channels currently expects a scalar scene unit")
    return x / torch.pow(u, exps)

"""Utilities for exact equivariance to a change of world-length unit.

A quantity with length exponent k transforms as x' = s**k * x when the world
coordinate unit is reparameterized by a positive scalar s. Examples:

- RGB, opacity, probabilities: k = 0
- metric depth, camera translation, Gaussian means/scales: k = +1
- inverse depth / disparity in world units: k = -1
- covariance: k = +2

`LengthGauge.factor` is the current scene's unit scale relative to a chosen
canonical convention. Canonicalization divides by factor**k; restoration
multiplies by factor**k. This is ordinary dimensional analysis expressed as a
small tensor API so neural paths cannot silently mix incompatible units.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def _broadcast_factor(factor: Tensor, value: Tensor) -> Tensor:
    if factor.ndim > value.ndim:
        raise ValueError("factor cannot have more dimensions than value")
    return factor.reshape(*factor.shape, *((1,) * (value.ndim - factor.ndim)))


@dataclass(frozen=True)
class LengthGauge:
    """Positive scale mapping the current world unit to a canonical unit."""

    factor: Tensor

    def __post_init__(self) -> None:
        if not torch.is_floating_point(self.factor):
            raise TypeError("factor must be floating point")
        if torch.any(~torch.isfinite(self.factor)) or torch.any(self.factor <= 0):
            raise ValueError("factor must be finite and strictly positive")

    @classmethod
    def from_scale_carrier(
        cls,
        current: Tensor,
        nominal: Tensor | float,
        *,
        reduce_dims: tuple[int, ...] = (),
        eps: float = 1e-12,
    ) -> "LengthGauge":
        """Build a gauge from a known L^1 carrier such as a preprocessing scale.

        `current` and `nominal` must encode the *same semantic quantity*. For
        example, a model trained with near=0.5 can use current_near / 0.5 when
        the whole camera coordinate system is rescaled consistently.
        """
        if reduce_dims:
            current = current.median(dim=reduce_dims[0]).values if len(reduce_dims) == 1 else _median_dims(current, reduce_dims)
        nominal_t = torch.as_tensor(nominal, dtype=current.dtype, device=current.device)
        factor = current / nominal_t.clamp_min(eps)
        return cls(factor)

    def canonicalize(self, value: Tensor, length_exponent: float) -> Tensor:
        """Map x ~ L^k from the current gauge into canonical units."""
        scale = _broadcast_factor(self.factor, value).pow(length_exponent)
        return value / scale

    def restore(self, value: Tensor, length_exponent: float) -> Tensor:
        """Map canonical x ~ L^k back into the current world gauge."""
        scale = _broadcast_factor(self.factor, value).pow(length_exponent)
        return value * scale


def _median_dims(x: Tensor, dims: tuple[int, ...]) -> Tensor:
    # Flatten selected trailing/view dimensions while preserving batch prefix.
    dims = tuple(d if d >= 0 else x.ndim + d for d in dims)
    keep = [d for d in range(x.ndim) if d not in dims]
    perm = keep + list(dims)
    y = x.permute(perm)
    n_reduce = 1
    for d in dims:
        n_reduce *= x.shape[d]
    y = y.reshape(*[x.shape[d] for d in keep], n_reduce)
    return y.median(dim=-1).values


def relative_unit_gap(reference: Tensor, transformed_undone: Tensor, eps: float = 1e-12) -> Tensor:
    """Relative RMS consistency gap after both quantities share the same gauge."""
    num = (transformed_undone - reference).square().mean().sqrt()
    den = reference.square().mean().sqrt().clamp_min(eps)
    return num / den

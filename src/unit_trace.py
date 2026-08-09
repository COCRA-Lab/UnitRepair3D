"""Runtime metamorphic diagnostics for length-unit equivariance.

UnitTrace does not require a model to expose physical-unit annotations.  Given a
reference tensor ``z`` and the corresponding tensors observed after equivalent
world-unit reparameterizations ``s``, it tests the hypotheses

    z_s = s**k z

for candidate length exponents ``k``.  A low residual for one exponent means the
activation behaves like a well-typed quantity L^k.  A high residual for every
candidate flags a unit-leakage boundary or a tensor that mixes dimensions.

This is a diagnostic, not a proof of semantic dimension: a numerically constant
activation can fit k=0 even if the programmer intended it to represent depth.
The useful signal is therefore the fitted exponent *together with* the semantic
contract expected at that interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import Tensor


DEFAULT_EXPONENTS: tuple[int, ...] = (-2, -1, 0, 1, 2)


def relative_rms(candidate: Tensor, reference: Tensor, eps: float = 1e-12) -> Tensor:
    """Relative RMS discrepancy with a stable reference-energy denominator."""
    a = candidate.float()
    b = reference.float()
    num = (a - b).square().mean().sqrt()
    den = b.square().mean().sqrt().clamp_min(eps)
    return num / den


@dataclass(frozen=True)
class ExponentFit:
    exponent: int
    aggregate_gap: float
    per_scale_gap: dict[float, float]
    runner_up_exponent: int
    runner_up_gap: float

    @property
    def margin(self) -> float:
        """Runner-up minus best aggregate gap; larger means less ambiguous."""
        return self.runner_up_gap - self.aggregate_gap


def fit_length_exponent(
    reference: Tensor,
    observations: Iterable[tuple[float, Tensor]],
    candidates: Sequence[int] = DEFAULT_EXPONENTS,
    eps: float = 1e-12,
) -> ExponentFit:
    """Fit the discrete exponent k in z_s ~= s**k z over multiple scales.

    The aggregate score is the root-mean-square of per-scale relative-RMS gaps.
    RMS aggregation penalizes a hypothesis that happens to fit one scale while
    failing badly at another.
    """
    obs = [(float(s), z) for s, z in observations]
    if not obs:
        raise ValueError("at least one scaled observation is required")
    if not candidates:
        raise ValueError("at least one exponent candidate is required")
    if any(s <= 0 for s, _ in obs):
        raise ValueError("world-unit scales must be positive")

    scored: list[tuple[float, int, dict[float, float]]] = []
    for k in candidates:
        gaps: dict[float, float] = {}
        for s, z_s in obs:
            undone = z_s / (s ** int(k))
            gaps[s] = float(relative_rms(undone, reference, eps))
        aggregate = sum(v * v for v in gaps.values()) ** 0.5 / (len(gaps) ** 0.5)
        scored.append((aggregate, int(k), gaps))
    scored.sort(key=lambda x: (x[0], abs(x[1]), x[1]))
    best, second = scored[0], scored[1] if len(scored) > 1 else scored[0]
    return ExponentFit(
        exponent=best[1],
        aggregate_gap=best[0],
        per_scale_gap=best[2],
        runner_up_exponent=second[1],
        runner_up_gap=second[0],
    )


def expected_exponent_gap(
    reference: Tensor,
    observations: Iterable[tuple[float, Tensor]],
    expected_exponent: int,
    eps: float = 1e-12,
) -> float:
    """RMS Unit-GCG when the semantic contract already specifies exponent k."""
    obs = [(float(s), z) for s, z in observations]
    if not obs:
        raise ValueError("at least one scaled observation is required")
    gaps = [float(relative_rms(z / (s ** expected_exponent), reference, eps)) for s, z in obs]
    return (sum(g * g for g in gaps) / len(gaps)) ** 0.5

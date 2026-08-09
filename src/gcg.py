"""Gauge Consistency Gap utilities for feed-forward 3D reconstruction.

The convention throughout this file is a world-coordinate similarity

    x' = s R x + t,   s > 0, R in SO(3).

Images and intrinsics are unchanged. Camera-to-world matrices, metric depth
bounds and any persistent 3D Gaussian representation are reparameterized.

For a physically identical prediction we expect:

* camera-local depth: d' = s d;
* Gaussian mean:      mu' = s R mu + t;
* Gaussian covariance: Sigma' = s^2 R Sigma R^T.

The comparison functions undo the supplied gauge before computing errors.
They intentionally do not compare spherical-harmonic coefficients under a
rotation: SH coefficients transform in a representation of SO(3), so treating
them as invariant would be mathematically wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class SimilarityGauge:
    """A world-coordinate similarity x' = scale * rotation @ x + translation."""

    scale: Tensor
    rotation: Tensor
    translation: Tensor


def identity_gauge(*, device=None, dtype=torch.float32) -> SimilarityGauge:
    return SimilarityGauge(
        scale=torch.tensor(1.0, device=device, dtype=dtype),
        rotation=torch.eye(3, device=device, dtype=dtype),
        translation=torch.zeros(3, device=device, dtype=dtype),
    )


def axis_angle_rotation(axis: Tensor, angle_radians: float | Tensor) -> Tensor:
    """Return an SO(3) matrix from an axis and angle using Rodrigues' formula."""

    axis = axis / axis.norm().clamp_min(torch.finfo(axis.dtype).eps)
    angle = torch.as_tensor(angle_radians, device=axis.device, dtype=axis.dtype)
    x, y, z = axis.unbind()
    zero = torch.zeros((), device=axis.device, dtype=axis.dtype)
    k = torch.stack(
        [
            torch.stack([zero, -z, y]),
            torch.stack([z, zero, -x]),
            torch.stack([-y, x, zero]),
        ]
    )
    eye = torch.eye(3, device=axis.device, dtype=axis.dtype)
    return eye + torch.sin(angle) * k + (1.0 - torch.cos(angle)) * (k @ k)


def apply_gauge_to_c2w(c2w: Tensor, gauge: SimilarityGauge) -> Tensor:
    """Apply the world gauge to OpenCV-style camera-to-world matrices."""

    if c2w.shape[-2:] != (4, 4):
        raise ValueError("c2w must end in [4, 4]")
    if torch.any(gauge.scale <= 0):
        raise ValueError("gauge scale must be positive")

    out = c2w.clone()
    out[..., :3, :3] = gauge.rotation @ c2w[..., :3, :3]
    centers = c2w[..., :3, 3]
    out[..., :3, 3] = (
        gauge.scale * (gauge.rotation @ centers.unsqueeze(-1)).squeeze(-1)
        + gauge.translation
    )
    return out


def apply_gauge_to_context(context: dict[str, Any], gauge: SimilarityGauge) -> dict[str, Any]:
    """Clone a DepthSplat-style context dictionary under an equivalent gauge."""

    out = dict(context)
    out["extrinsics"] = apply_gauge_to_c2w(context["extrinsics"], gauge)
    out["near"] = context["near"] * gauge.scale
    out["far"] = context["far"] * gauge.scale
    return out


def undo_gauge_points(points: Tensor, gauge: SimilarityGauge) -> Tensor:
    """Map points expressed in the transformed world back to the original world."""

    return (
        gauge.rotation.transpose(-1, -2)
        @ (points - gauge.translation).unsqueeze(-1)
    ).squeeze(-1) / gauge.scale


def undo_gauge_covariances(covariances: Tensor, gauge: SimilarityGauge) -> Tensor:
    """Map covariance tensors in the transformed world back to the original world."""

    rt = gauge.rotation.transpose(-1, -2)
    return (rt @ covariances @ gauge.rotation) / gauge.scale.square()


def undo_gauge_depth(depth: Tensor, gauge: SimilarityGauge) -> Tensor:
    """Metric camera-local depth scales with the positive similarity scale only."""

    return depth / gauge.scale


def _error_summary(reference: Tensor, candidate: Tensor, eps: float = 1e-8) -> dict[str, float]:
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {tuple(reference.shape)} vs {tuple(candidate.shape)}")
    delta = (candidate - reference).abs().reshape(-1).float()
    denom = reference.abs().reshape(-1).float().mean().clamp_min(eps)
    return {
        "mae": float(delta.mean().item()),
        "rmse": float(delta.square().mean().sqrt().item()),
        "p95_abs": float(torch.quantile(delta, 0.95).item()),
        "max_abs": float(delta.max().item()),
        "relative_mae": float((delta.mean() / denom).item()),
    }


def depth_gcg(reference_depth: Tensor, transformed_depth: Tensor, gauge: SimilarityGauge) -> dict[str, float]:
    """Compare depth after undoing the similarity scale."""

    return _error_summary(reference_depth, undo_gauge_depth(transformed_depth, gauge))


def gaussian_geometry_gcg(
    reference_means: Tensor,
    reference_covariances: Tensor,
    transformed_means: Tensor,
    transformed_covariances: Tensor,
    gauge: SimilarityGauge,
) -> dict[str, float]:
    """Compare persistent Gaussian geometry after undoing the world gauge."""

    mean_metrics = _error_summary(reference_means, undo_gauge_points(transformed_means, gauge))
    cov_metrics = _error_summary(
        reference_covariances,
        undo_gauge_covariances(transformed_covariances, gauge),
    )
    return {
        **{f"mean_{key}": value for key, value in mean_metrics.items()},
        **{f"cov_{key}": value for key, value in cov_metrics.items()},
    }


def scalar_field_gcg(reference: Tensor, transformed: Tensor) -> dict[str, float]:
    """Compare a gauge-invariant scalar field such as opacity."""

    return _error_summary(reference, transformed)

"""Metrics and exact undo maps for Gauge Consistency Gap experiments."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor


@dataclass(frozen=True)
class GaugeSpec:
    scale: float = 1.0
    rotation: Tensor | None = None
    translation: Tensor | None = None


def identity_rotation(device=None, dtype=None) -> Tensor:
    return torch.eye(3, device=device, dtype=dtype)


def undo_similarity_points(points: Tensor, scale: float, rotation: Tensor, translation: Tensor) -> Tensor:
    """Undo x' = s R x + t for arbitrary leading dimensions ending in xyz."""
    return ((rotation.transpose(-1, -2) @ (points - translation).unsqueeze(-1)).squeeze(-1)) / scale


def undo_similarity_covariances(cov: Tensor, scale: float, rotation: Tensor) -> Tensor:
    """Undo Sigma' = s^2 R Sigma R^T."""
    rt = rotation.transpose(-1, -2)
    return (rt @ cov @ rotation) / (scale * scale)


def relative_l1(a: Tensor, b: Tensor, eps: float = 1e-8) -> Tensor:
    return (a - b).abs().mean() / b.abs().mean().clamp_min(eps)


def relative_l2(a: Tensor, b: Tensor, eps: float = 1e-8) -> Tensor:
    return torch.sqrt((a - b).square().mean()) / torch.sqrt(b.square().mean()).clamp_min(eps)


def max_abs(a: Tensor, b: Tensor) -> Tensor:
    return (a - b).abs().max()


def covariance_logdet_shift(a: Tensor, b: Tensor, eps: float = 1e-12) -> Tensor:
    """Mean absolute log-volume shift; 0 means identical Gaussian volume."""
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    la = torch.linalg.slogdet(a + eps * eye).logabsdet
    lb = torch.linalg.slogdet(b + eps * eye).logabsdet
    return (la - lb).abs().mean()

"""Differentiable scene-conditioned gauge canonicalization.

This module is intentionally standalone.  It does not copy code from the
source inspiration repository.

The key construction is simple: view weights depend only on gauge-invariant
image/global features.  The anchor is a weighted barycenter of camera centers,
and the base scale is a weighted RMS radius.  Therefore, under a global
positive scale + translation C' = a C + b, the anchor and scale transform as
c' = a c + b and s' = a s.  The normalized centers are invariant by
construction.  A learned positive scale multiplier can still adapt the
canonical extent without breaking this property.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn


@dataclass
class GaugeOutput:
    normalized: Tensor
    anchor: Tensor
    scale: Tensor
    weights: Tensor


class SoftGaugeCanonicalizer(nn.Module):
    """Content-conditioned soft anchor and scale for multi-view geometry.

    Args:
        feature_dim: Dimension of one gauge-invariant global feature per view.
        hidden_dim: Hidden width of the small weighting network.
        min_scale: Numerical floor applied to the RMS scene radius.
        learn_scale_multiplier: If true, predict a bounded positive multiplier
            from pooled image features.  The multiplier is gauge invariant, so
            scale equivariance is preserved.

    Inputs:
        points: [B, V, ..., 3].  The first two axes must match view_features.
        view_features: [B, V, D].  These should be image/global features that
            do not themselves depend on the arbitrary world-coordinate gauge.
        valid: optional [B, V] boolean mask.

    Returns:
        GaugeOutput where ``normalized`` has the same shape as points.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 128,
        min_scale: float = 1e-6,
        learn_scale_multiplier: bool = True,
    ) -> None:
        super().__init__()
        self.min_scale = float(min_scale)
        self.learn_scale_multiplier = bool(learn_scale_multiplier)

        self.weight_net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        if self.learn_scale_multiplier:
            self.scale_net = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Linear(feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
            # Start as the deterministic weighted-RMS canonicalizer.
            nn.init.zeros_(self.scale_net[-1].weight)
            nn.init.zeros_(self.scale_net[-1].bias)
        else:
            self.scale_net = None

    @staticmethod
    def _broadcast_view_tensor(x: Tensor, target_ndim: int) -> Tensor:
        # [B,V,C] -> [B,V,1,...,1,C]
        for _ in range(target_ndim - x.ndim):
            x = x.unsqueeze(2)
        return x

    def forward(
        self,
        points: Tensor,
        view_features: Tensor,
        valid: Optional[Tensor] = None,
    ) -> GaugeOutput:
        if points.ndim < 3 or points.shape[-1] != 3:
            raise ValueError("points must have shape [B,V,...,3]")
        if view_features.ndim != 3:
            raise ValueError("view_features must have shape [B,V,D]")
        if points.shape[:2] != view_features.shape[:2]:
            raise ValueError("points and view_features must share [B,V]")

        logits = self.weight_net(view_features).squeeze(-1)  # [B,V]
        if valid is not None:
            if valid.shape != logits.shape:
                raise ValueError("valid must have shape [B,V]")
            logits = logits.masked_fill(~valid.bool(), torch.finfo(logits.dtype).min)

        weights = torch.softmax(logits, dim=1)  # [B,V]

        # Collapse all per-view spatial samples before estimating a view's
        # representative center.  For camera centers, there are no extra axes.
        if points.ndim == 3:
            representatives = points
        else:
            spatial_dims = tuple(range(2, points.ndim - 1))
            representatives = points.mean(dim=spatial_dims)  # [B,V,3]

        anchor = (weights.unsqueeze(-1) * representatives).sum(dim=1, keepdim=True)
        centered_reps = representatives - anchor
        radius2 = centered_reps.square().sum(dim=-1)
        base_scale = torch.sqrt(
            (weights * radius2).sum(dim=1, keepdim=True).clamp_min(self.min_scale**2)
        ).unsqueeze(-1)  # [B,1,1]

        if self.scale_net is not None:
            pooled_feat = (weights.unsqueeze(-1) * view_features).sum(dim=1)
            # Bounded multiplier in roughly [exp(-1), exp(1)] at initialization 1.
            log_multiplier = torch.tanh(self.scale_net(pooled_feat)).unsqueeze(-1)
            scale = base_scale * torch.exp(log_multiplier)
        else:
            scale = base_scale

        anchor_b = self._broadcast_view_tensor(anchor, points.ndim)
        scale_b = self._broadcast_view_tensor(scale, points.ndim)
        normalized = (points - anchor_b) / scale_b

        return GaugeOutput(
            normalized=normalized,
            anchor=anchor,
            scale=scale,
            weights=weights,
        )


def apply_scale_translation_gauge(points: Tensor, scale: Tensor, translation: Tensor) -> Tensor:
    """Apply x -> a*x+b to [B,V,...,3] points for stress tests.

    ``scale`` is [B,1,1] and ``translation`` is [B,1,3].
    """
    if torch.any(scale <= 0):
        raise ValueError("scale must be positive")
    s = scale
    t = translation
    while s.ndim < points.ndim:
        s = s.unsqueeze(2)
    while t.ndim < points.ndim:
        t = t.unsqueeze(2)
    return points * s + t

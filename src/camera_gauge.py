"""Camera/world gauge transforms for controlled 3D reconstruction stress tests."""

from __future__ import annotations

import torch
from torch import Tensor


def transform_c2w_similarity(
    c2w: Tensor,
    world_rotation: Tensor,
    world_scale: Tensor,
    world_translation: Tensor,
) -> Tensor:
    """Apply x'_w = s R_g x_w + t_g to camera-to-world matrices.

    Shapes:
      c2w: [..., 4, 4]
      world_rotation: broadcastable [..., 3, 3]
      world_scale: broadcastable scalar or [..., 1, 1]
      world_translation: broadcastable [..., 3]
    """
    if c2w.shape[-2:] != (4, 4):
        raise ValueError("c2w must end in [4,4]")
    if world_rotation.shape[-2:] != (3, 3):
        raise ValueError("world_rotation must end in [3,3]")
    if torch.any(world_scale <= 0):
        raise ValueError("world_scale must be positive")

    out = c2w.clone()
    r = c2w[..., :3, :3]
    t = c2w[..., :3, 3]

    s = world_scale
    while s.ndim < t.ndim:
        s = s.unsqueeze(-1)

    out[..., :3, :3] = world_rotation @ r
    out[..., :3, 3] = s * (world_rotation @ t.unsqueeze(-1)).squeeze(-1) + world_translation
    return out


def transform_depth_bounds(near: Tensor, far: Tensor, world_scale: Tensor) -> tuple[Tensor, Tensor]:
    """Depth bounds scale with the same positive world scale."""
    s = world_scale
    while s.ndim < near.ndim:
        s = s.unsqueeze(-1)
    return near * s, far * s


def transform_gaussians_similarity(
    means: Tensor,
    covariances: Tensor,
    world_rotation: Tensor,
    world_scale: Tensor,
    world_translation: Tensor,
) -> tuple[Tensor, Tensor]:
    """Transform Gaussian means/covariances under a global similarity gauge."""
    s = world_scale
    while s.ndim < means.ndim:
        s = s.unsqueeze(-1)

    means_out = s * (world_rotation @ means.unsqueeze(-1)).squeeze(-1) + world_translation

    s2 = world_scale.square()
    while s2.ndim < covariances.ndim - 2:
        s2 = s2.unsqueeze(-1)
    cov_out = s2[..., None, None] * (world_rotation @ covariances @ world_rotation.transpose(-1, -2))
    return means_out, cov_out

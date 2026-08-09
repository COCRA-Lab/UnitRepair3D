import math

import torch

from src.gcg import (
    SimilarityGauge,
    apply_gauge_to_c2w,
    axis_angle_rotation,
    depth_gcg,
    gaussian_geometry_gcg,
    undo_gauge_covariances,
    undo_gauge_points,
)


def _gauge(dtype=torch.float64):
    r = axis_angle_rotation(torch.tensor([1.0, 2.0, -0.5], dtype=dtype), math.radians(37.0))
    return SimilarityGauge(
        scale=torch.tensor(3.7, dtype=dtype),
        rotation=r,
        translation=torch.tensor([4.0, -2.0, 7.0], dtype=dtype),
    )


def test_point_and_covariance_roundtrip():
    torch.manual_seed(2)
    gauge = _gauge()
    points = torch.randn(2, 11, 3, dtype=torch.float64)
    a = torch.randn(2, 11, 3, 3, dtype=torch.float64)
    cov = a @ a.transpose(-1, -2)

    points_t = gauge.scale * (gauge.rotation @ points.unsqueeze(-1)).squeeze(-1) + gauge.translation
    cov_t = gauge.scale.square() * (gauge.rotation @ cov @ gauge.rotation.T)

    torch.testing.assert_close(undo_gauge_points(points_t, gauge), points, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(undo_gauge_covariances(cov_t, gauge), cov, rtol=1e-10, atol=1e-10)


def test_depth_and_gaussian_gcg_zero_for_exact_equivariance():
    torch.manual_seed(3)
    gauge = _gauge()
    depth = torch.rand(2, 4, 8, 9, dtype=torch.float64) + 0.2
    means = torch.randn(2, 100, 3, dtype=torch.float64)
    a = torch.randn(2, 100, 3, 3, dtype=torch.float64)
    cov = a @ a.transpose(-1, -2)

    depth_t = depth * gauge.scale
    means_t = gauge.scale * (gauge.rotation @ means.unsqueeze(-1)).squeeze(-1) + gauge.translation
    cov_t = gauge.scale.square() * (gauge.rotation @ cov @ gauge.rotation.T)

    d = depth_gcg(depth, depth_t, gauge)
    g = gaussian_geometry_gcg(means, cov, means_t, cov_t, gauge)
    assert d["max_abs"] < 1e-12
    assert g["mean_max_abs"] < 1e-12
    assert g["cov_max_abs"] < 1e-10


def test_c2w_similarity_preserves_rotation_and_transforms_center():
    gauge = _gauge()
    c2w = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
    c2w[:, :3, 3] = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, -2.0, 3.0], [-0.5, 0.2, 4.0]],
        dtype=torch.float64,
    )
    out = apply_gauge_to_c2w(c2w, gauge)
    expected_center = gauge.scale * (gauge.rotation @ c2w[:, :3, 3].T).T + gauge.translation
    torch.testing.assert_close(out[:, :3, 3], expected_center)
    torch.testing.assert_close(out[:, :3, :3], gauge.rotation @ c2w[:, :3, :3])

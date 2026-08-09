import torch

from src.softgauge import SoftGaugeCanonicalizer, apply_scale_translation_gauge


def _sample(batch=3, views=7, dim=16):
    torch.manual_seed(7)
    centers = torch.randn(batch, views, 3, dtype=torch.float64)
    feats = torch.randn(batch, views, dim, dtype=torch.float64)
    return centers, feats


def test_exact_translation_scale_gauge_invariance():
    centers, feats = _sample()
    model = SoftGaugeCanonicalizer(feature_dim=feats.shape[-1], hidden_dim=24).double()

    out = model(centers, feats)
    a = torch.tensor([0.2, 3.7, 11.0], dtype=torch.float64).view(-1, 1, 1)
    b = torch.tensor(
        [[100.0, -8.0, 3.0], [-2.0, 5.0, 9.0], [0.3, -0.7, 4.2]],
        dtype=torch.float64,
    ).view(-1, 1, 3)
    transformed = apply_scale_translation_gauge(centers, a, b)
    out_t = model(transformed, feats)

    torch.testing.assert_close(out.normalized, out_t.normalized, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(out.weights, out_t.weights, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(out_t.anchor, out.anchor * a + b, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(out_t.scale, out.scale * a, rtol=1e-9, atol=1e-9)


def test_gradients_reach_weight_and_scale_heads():
    centers, feats = _sample(batch=2, views=5, dim=8)
    centers.requires_grad_(True)
    feats.requires_grad_(True)
    model = SoftGaugeCanonicalizer(feature_dim=8, hidden_dim=16).double()

    out = model(centers, feats)
    # Include anchor/scale so the test exercises both heads at initialization.
    loss = out.normalized.square().mean() + 0.1 * out.anchor.square().mean() + 0.1 * out.scale.mean()
    loss.backward()

    assert centers.grad is not None and torch.isfinite(centers.grad).all()
    assert feats.grad is not None and torch.isfinite(feats.grad).all()
    assert model.weight_net[-1].weight.grad is not None
    assert torch.isfinite(model.weight_net[-1].weight.grad).all()
    assert model.scale_net[-1].weight.grad is not None
    assert torch.isfinite(model.scale_net[-1].weight.grad).all()


def test_spatial_points_supported():
    torch.manual_seed(11)
    points = torch.randn(2, 4, 5, 6, 3)
    feats = torch.randn(2, 4, 12)
    model = SoftGaugeCanonicalizer(feature_dim=12)
    out = model(points, feats)
    assert out.normalized.shape == points.shape
    assert out.anchor.shape == (2, 1, 3)
    assert out.scale.shape == (2, 1, 1)
    assert out.weights.shape == (2, 4)

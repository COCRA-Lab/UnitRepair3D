import torch
from src.gcg_metrics import undo_similarity_points, undo_similarity_covariances


def test_similarity_undo_roundtrip():
    torch.manual_seed(3)
    x = torch.randn(2, 9, 3, dtype=torch.float64)
    a = torch.randn(2, 9, 3, 3, dtype=torch.float64)
    cov = a @ a.transpose(-1, -2) + 1e-3 * torch.eye(3, dtype=torch.float64)
    theta = torch.tensor(0.43, dtype=torch.float64)
    c, s = torch.cos(theta), torch.sin(theta)
    r = torch.tensor([[c,-s,0.0],[s,c,0.0],[0.0,0.0,1.0]], dtype=torch.float64)
    scale = 4.2
    t = torch.tensor([1.0, -5.0, 2.0], dtype=torch.float64)
    xp = scale * (r @ x.unsqueeze(-1)).squeeze(-1) + t
    cp = scale**2 * (r @ cov @ r.T)
    torch.testing.assert_close(undo_similarity_points(xp, scale, r, t), x)
    torch.testing.assert_close(undo_similarity_covariances(cp, scale, r), cov)

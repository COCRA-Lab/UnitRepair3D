"""Probe scale-gauge equivariance of a baseline GaussianAdapter without checkpoints.

Run separately for DepthSplat and MVSplat because both repositories expose a
package named ``src``.  The raw network outputs are held fixed.  This isolates
whether the adapter's *parameterization itself* enforces the correct Sim(3)
scaling law Sigma' = s^2 Sigma.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", choices=["depthsplat", "mvsplat"])
    ap.add_argument("--scale", type=float, default=5.0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    repo = ROOT / "third_party" / args.baseline
    sys.path.insert(0, str(repo))
    from src.model.encoder.common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg  # noqa: E402

    torch.manual_seed(23)
    device = torch.device(args.device)
    adapter = GaussianAdapter(GaussianAdapterCfg(gaussian_scale_min=1e-4, gaussian_scale_max=1.0, sh_degree=2)).to(device)
    d_in = adapter.d_in

    # Shapes mirror one view / a handful of rays / one surface / one sample.
    b, v, r, srf, spp = 1, 1, 32, 1, 1
    ext = torch.eye(4, device=device).view(1,1,1,1,1,4,4).expand(b,v,r,srf,spp,4,4).clone()
    ext[..., :3, 3] = torch.tensor([1.2, -0.4, 2.0], device=device)
    intr = torch.tensor([[1.2,0.0,0.5],[0.0,1.2,0.5],[0.0,0.0,1.0]], device=device).view(1,1,1,1,1,3,3).expand(b,v,r,srf,spp,3,3).clone()
    xy = torch.rand(b,v,r,srf,spp,2, device=device)
    depth = torch.linspace(1.0, 4.0, r, device=device).view(1,1,r,1,1)
    opacity = torch.full((b,v,r,srf,spp), 0.7, device=device)
    raw = torch.randn(b,v,r,srf,spp,d_in, device=device) * 0.2
    # Avoid near-zero quaternion pathologies for a structural scale test.
    raw[..., 3:7] += torch.tensor([0.1, -0.2, 0.3, 1.0], device=device)

    kwargs = {}
    if args.baseline == "depthsplat":
        kwargs["input_images"] = torch.rand(b, v, 3, 4, 8, device=device)
        # r must equal H*W when DepthSplat initializes SH from input pixels.
        r = 32

    out = adapter(ext, intr, xy, depth, opacity, raw, (4,8), **kwargs)
    ext_s = ext.clone()
    ext_s[..., :3, 3] *= args.scale
    out_s = adapter(ext_s, intr, xy, depth * args.scale, opacity, raw, (4,8), **kwargs)

    means_expected = out.means * args.scale
    cov_expected = out.covariances * (args.scale ** 2)
    means_rel = (out_s.means - means_expected).norm() / means_expected.norm().clamp_min(1e-12)
    cov_rel = (out_s.covariances - cov_expected).norm() / cov_expected.norm().clamp_min(1e-12)
    cov_ratio = (out_s.covariances.norm() / out.covariances.norm().clamp_min(1e-12)).item()

    print({
        "baseline": args.baseline,
        "scale": args.scale,
        "means_relative_error": float(means_rel),
        "covariance_relative_error_vs_s2_law": float(cov_rel),
        "observed_covariance_norm_ratio": cov_ratio,
        "expected_covariance_norm_ratio": args.scale ** 2,
    })


if __name__ == "__main__":
    main()

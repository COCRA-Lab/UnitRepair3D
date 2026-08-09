"""No-checkpoint sanity probe for DepthSplat's deterministic plane-sweep geometry.

A correct Sim(3) stress harness must not manufacture a scale gap inside the
projective warp itself.  If relative translation and metric depth are both
scaled by s, image-plane samples should be unchanged up to floating error.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
DEPTHSPLAT = ROOT / "third_party" / "depthsplat"
sys.path.insert(0, str(DEPTHSPLAT))
from src.model.encoder.unimatch.matching import warp_with_pose_depth_candidates  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--scale", type=float, default=7.0)
    args = ap.parse_args()

    torch.manual_seed(17)
    device = torch.device(args.device)
    dtype = torch.float32
    b, c, d, h, w = 1, 8, 12, 20, 28
    feature = torch.randn(b, c, h, w, device=device, dtype=dtype)
    k = torch.tensor([[25.0, 0.0, 13.5], [0.0, 25.0, 9.5], [0.0, 0.0, 1.0]], device=device, dtype=dtype)[None]
    pose = torch.eye(4, device=device, dtype=dtype)[None]
    pose[:, :3, 3] = torch.tensor([0.4, -0.15, 0.08], device=device)
    depth = torch.linspace(0.8, 8.0, d, device=device, dtype=dtype).view(1, d, 1, 1).expand(b, d, h, w)

    ref = warp_with_pose_depth_candidates(feature, k, pose, depth)
    pose_s = pose.clone()
    pose_s[:, :3, 3] *= args.scale
    got = warp_with_pose_depth_candidates(feature, k, pose_s, depth * args.scale)

    diff = (ref - got).abs()
    print({
        "scale": args.scale,
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "ref_abs_mean": float(ref.abs().mean()),
    })


if __name__ == "__main__":
    main()

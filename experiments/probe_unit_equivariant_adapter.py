"""Zero-training unit-equivariant adapter for a pretrained DepthSplat encoder.

Unlike full coordinate canonicalization, this probe leaves the already-correct
projective matching geometry untouched. It only normalizes neural paths that
consume or emit dimensional quantities:

1. DPT upsampler input inverse depth is multiplied by q/q0; its residual output
   is divided by q/q0. This makes the residual transform as inverse depth.
2. The metric-depth channel entering the Gaussian regressor is divided by q/q0,
   making that learned feature dimensionless with respect to the scene unit.
3. Gaussian covariance at the encoder output boundary is multiplied by
   (q/q0)^2, imposing the correct world-length law. This is done at the
   boundary because DepthSplat calls ``gaussian_adapter.forward`` directly,
   bypassing ordinary PyTorch module hooks.

q is a translation-invariant, positively homogeneous camera-set RMS extent.
q0 is a fixed calibration extent representing the checkpoint's nominal unit.
When q == q0, this adapter is exactly identity (up to floating arithmetic).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from run_depthsplat_gcg import load_context, make_encoder, summarize, todev, transform  # noqa: E402


def camera_rms_extent(context: dict, eps: float = 1e-8) -> torch.Tensor:
    centers = context["extrinsics"][..., :3, 3]
    centered = centers - centers.mean(dim=1, keepdim=True)
    return torch.sqrt(centered.square().sum(dim=-1).mean(dim=1)).clamp_min(eps)


def rel2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.sqrt((a - b).square().mean())
        / torch.sqrt(b.square().mean()).clamp_min(1e-12)
    )


def drift(raw: dict, adapted: dict) -> dict[str, float]:
    r, a = raw["gaussians"], adapted["gaussians"]
    return {
        "depth_rel_l2": rel2(adapted["depths"], raw["depths"]),
        "means_rel_l2": rel2(a.means, r.means),
        "cov_rel_l2": rel2(a.covariances, r.covariances),
        "opacity_rel_l2": rel2(a.opacities, r.opacities),
        "harmonics_rel_l2": rel2(a.harmonics, r.harmonics),
    }


class UnitAdapterHooks:
    """Temporary hooks; no third-party source or checkpoint is modified."""

    def __init__(self, encoder, q0: float, scale_stat: str = "camera-rms"):
        self.encoder = encoder
        self.q0 = float(q0)
        self.scale_stat = scale_stat
        self.factor = 1.0
        self.handles = []

    def set_context(self, context: dict) -> float:
        if self.scale_stat == "camera-rms":
            q = float(camera_rms_extent(context).item())
        elif self.scale_stat == "near":
            # near is a metric length and transforms as near' = s * near under
            # a legal global change of world unit. Median makes it view-robust.
            q = float(context["near"].median().item())
        else:
            raise ValueError(f"unknown scale_stat: {self.scale_stat}")
        self.factor = q / self.q0
        return q

    def install(self):
        # DPT consumes inverse depth. Canonicalize its dimensional input.
        def dpt_pre(module, args, kwargs):
            kwargs = dict(kwargs)
            kwargs["depth"] = kwargs["depth"] * self.factor
            return args, kwargs

        # DPT predicts a residual inverse depth; map it back to current units.
        def dpt_post(module, args, kwargs, output):
            return output / self.factor

        # Encoder concat = RGB(3), metric depth(1), match prob(1), features(...).
        def gaussian_regressor_pre(module, args):
            (x,) = args
            x = x.clone()
            x[:, 3:4] = x[:, 3:4] / self.factor
            return (x,)

        self.handles = [
            self.encoder.depth_predictor.upsampler.register_forward_pre_hook(dpt_pre, with_kwargs=True),
            self.encoder.depth_predictor.upsampler.register_forward_hook(dpt_post, with_kwargs=True),
            self.encoder.gaussian_regressor.register_forward_pre_hook(gaussian_regressor_pre),
        ]
        return self

    def adapt_output(self, output: dict) -> dict:
        """Map Gaussian covariance from checkpoint units to the current gauge."""
        g = output["gaussians"]
        g_out = type(g)(
            means=g.means,
            covariances=g.covariances * (self.factor ** 2),
            harmonics=g.harmonics,
            opacities=g.opacities,
        )
        return {"depths": output["depths"], "gaussians": g_out}

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2, choices=[2, 4, 6])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--q0", type=float, default=2.2)
    ap.add_argument("--scale-stat", choices=["camera-rms", "near"], default="camera-rms")
    ap.add_argument("--scales", type=float, nargs="*", default=[0.8, 1.25, 0.3, 3.0])
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    scene, context = load_context(args.scene_index, args.views)
    encoder = make_encoder(device)

    def run_plain(x):
        with torch.inference_mode():
            return encoder(todev(x, device), global_step=0, deterministic=True, scene_names=[scene])

    raw_ref = run_plain(context)
    hooks = UnitAdapterHooks(encoder, args.q0, args.scale_stat).install()
    try:
        def run_adapted(x):
            q_local = hooks.set_context(x)
            return hooks.adapt_output(run_plain(x)), q_local

        ref, q = run_adapted(context)
        print(json.dumps({
            "event": "setup",
            "scene": scene,
            "views": args.views,
            "q0": args.q0,
            "scale_stat": args.scale_stat,
            "scale_stat_value": q,
            "factor_q_over_q0": hooks.factor,
            "intervention_drift": drift(raw_ref, ref),
        }, sort_keys=True), flush=True)

        t = (5.0, -3.0, 2.0)
        translated = transform(context, 1.0, t)
        got, _ = run_adapted(translated)
        print(json.dumps({
            "event": "result", "kind": "translation", "scale": 1.0,
            "translation": t, **summarize(ref, got, 1.0, t),
        }, sort_keys=True), flush=True)

        for s in args.scales:
            scaled = transform(context, s)
            got, _ = run_adapted(scaled)
            print(json.dumps({
                "event": "result", "kind": "scale", "scale": s,
                "translation": [0, 0, 0], **summarize(ref, got, s, (0, 0, 0)),
            }, sort_keys=True), flush=True)
    finally:
        hooks.close()


if __name__ == "__main__":
    main()

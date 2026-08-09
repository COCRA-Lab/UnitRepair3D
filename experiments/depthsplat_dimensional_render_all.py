#!/usr/bin/env python3
"""All-target render GCG for the checkpoint-preserving DepthSplat unit retrofit.

The adapter uses the near/far inverse-depth span as an explicit inverse-length
unit carrier relative to the released checkpoint convention (near=.5, far=200).
It leaves the native gauge exactly unchanged (a=1) and only converts tensors at
learned dimensional interfaces:

* DPT inverse-depth input: current -> reference units
* DPT inverse-depth residual: reference -> current units
* Gaussian-regressor metric-depth channel: current -> reference units
* Gaussian covariance: reference -> current world units
* projective-warp minimum depth epsilon: reference -> current world units

For each equivalent world scale, context and target cameras/bounds are scaled
consistently. We render all official target views and compare against the native
reference render, so the metric is purely gauge consistency, not GT accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from einops import rearrange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.depthsplat_gcg as G
import experiments.depthsplat_quality as Q

REF_INV_SPAN = 1.0 / 0.5 - 1.0 / 200.0


class GaugeState:
    a: float = 1.0  # current/reference inverse-length ratio; under x'=s x, a'=a/s


class DimensionalUpsampler(nn.Module):
    def __init__(self, base: nn.Module, state: GaugeState):
        super().__init__()
        self.base = base
        self.state = state

    def forward(
        self,
        mono_intermediate_features,
        cnn_features=None,
        mv_features=None,
        depth=None,
        **kwargs,
    ):
        if depth is None:
            raise RuntimeError("expected inverse-depth input")
        a = self.state.a
        residual_ref = self.base(
            mono_intermediate_features,
            cnn_features=cnn_features,
            mv_features=mv_features,
            depth=depth / a,
            **kwargs,
        )
        return residual_ref * a


class DimensionalGaussianAdapter(nn.Module):
    def __init__(self, base: nn.Module, state: GaugeState):
        super().__init__()
        self.base = base
        self.state = state
        self.d_in = base.d_in

    def forward(self, *args, **kwargs):
        g = self.base(*args, **kwargs)
        a = self.state.a
        # Support both the historical 4-field and newer 6-field Gaussian tuples.
        values = {
            "means": g.means,
            "covariances": g.covariances / (a * a),
            "harmonics": g.harmonics,
            "opacities": g.opacities,
        }
        if hasattr(g, "scales"):
            values["scales"] = g.scales / a
        if hasattr(g, "rotations"):
            values["rotations"] = g.rotations
        return type(g)(**values)


def install_dimensional_adapter(model, state: GaugeState):
    model.depth_predictor.upsampler = DimensionalUpsampler(
        model.depth_predictor.upsampler, state
    ).to(next(model.parameters()).device)
    model.gaussian_adapter = DimensionalGaussianAdapter(
        model.gaussian_adapter, state
    ).to(next(model.parameters()).device)

    # Gaussian regressor input layout in released DepthSplat:
    # RGB(3), metric depth(1), matching probability(1), learned features(...).
    def gaussian_regressor_pre(_module, inputs):
        (x,) = inputs
        y = x.clone()
        y[:, 3:4] *= state.a
        return (y,)

    gaussian_hook = model.gaussian_regressor.register_forward_pre_hook(gaussian_regressor_pre)

    # The original projective warp clamps camera-space Z at 1e-3. Z has length
    # exponent +1, so a fixed numerical epsilon is itself a unit leak. Preserve
    # the checkpoint value at a=1 and scale it as epsilon_current=epsilon_ref/a.
    import src.model.encoder.unimatch.mv_unimatch as mv_unimatch
    original_warp = mv_unimatch.warp_with_pose_depth_candidates

    def dimensional_warp(
        feature1,
        intrinsics,
        pose,
        depth,
        clamp_min_depth=1e-3,
        grid_sample_disable_cudnn=False,
    ):
        return original_warp(
            feature1,
            intrinsics,
            pose,
            depth,
            clamp_min_depth=clamp_min_depth / state.a,
            grid_sample_disable_cudnn=grid_sample_disable_cudnn,
        )

    mv_unimatch.warp_with_pose_depth_candidates = dimensional_warp

    def cleanup():
        gaussian_hook.remove()
        mv_unimatch.warp_with_pose_depth_candidates = original_warp

    return cleanup


def set_unit_state(state: GaugeState, context: dict) -> float:
    inv_span = float((context["near"].reciprocal() - context["far"].reciprocal()).mean())
    state.a = inv_span / REF_INV_SPAN
    return state.a


def pure_scale_gauge(gcg, scale: float, device, dtype):
    return gcg.SimilarityGauge(
        scale=torch.tensor(scale, device=device, dtype=dtype),
        rotation=torch.eye(3, device=device, dtype=dtype),
        translation=torch.zeros(3, device=device, dtype=dtype),
    )


def image_consistency(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    G.import_depthsplat()
    from src.evaluation.metrics import compute_psnr, compute_ssim

    ref = rearrange(reference.clamp(0, 1), "b v c h w -> (b v) c h w")
    cur = rearrange(candidate.clamp(0, 1), "b v c h w -> (b v) c h w")
    psnr = compute_psnr(ref, cur)
    ssim = compute_ssim(ref, cur)
    abs_err = (cur - ref).abs().reshape(cur.shape[0], -1).mean(dim=1)
    return {
        "psnr_to_reference_mean": float(psnr.mean().item()),
        "psnr_to_reference_min": float(psnr.min().item()),
        "ssim_to_reference_mean": float(ssim.mean().item()),
        "ssim_to_reference_min": float(ssim.min().item()),
        "mae_to_reference_mean": float(abs_err.mean().item()),
        "mae_to_reference_max": float(abs_err.max().item()),
        "num_targets": int(psnr.numel()),
    }


def gt_quality(target: dict, rendered: torch.Tensor) -> dict[str, float]:
    return Q.evaluate_images(target["image"], rendered.clamp(0, 1))


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    gcg = G.load_local_gcg_module()
    context_cpu, scene_info = G.load_context(args.views, args.scene_chunk)
    target_cpu, target_info = Q.load_target(args.views, args.scene_chunk, limit=None)
    context = G.to_device(context_cpu, device)
    target = G.to_device(target_cpu, device)

    model = G.make_encoder(train_depth_only=False).eval().to(device)
    state = GaugeState()
    cleanup = install_dimensional_adapter(model, state) if args.mode == "dimensional" else None

    try:
        if args.mode == "dimensional":
            set_unit_state(state, context)
        else:
            state.a = 1.0
        with torch.inference_mode():
            reference_pred = model(context, global_step=0, deterministic=True)
            reference_render = Q.render_gaussians(
                reference_pred["gaussians"], target, args.render_chunk
            )
        native_quality = gt_quality(target, reference_render)
        print(
            json.dumps(
                {
                    "kind": "reference",
                    "scene": scene_info["scene"],
                    "views": args.views,
                    "unit_ratio_a": state.a,
                    "native_quality": {
                        "psnr_mean": native_quality["psnr_mean"],
                        "ssim_mean": native_quality["ssim_mean"],
                    },
                },
                indent=2,
            ),
            flush=True,
        )

        results = {}
        for scale in args.scales:
            gauge = pure_scale_gauge(
                gcg, scale, device, context["extrinsics"].dtype
            )
            scaled_context = gcg.apply_gauge_to_context(context, gauge)
            scaled_target = gcg.apply_gauge_to_context(target, gauge)
            if args.mode == "dimensional":
                set_unit_state(state, scaled_context)
            else:
                state.a = 1.0
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                pred = model(scaled_context, global_step=0, deterministic=True)
                rendered = Q.render_gaussians(
                    pred["gaussians"], scaled_target, args.render_chunk
                )
            torch.cuda.synchronize(device)
            metrics = image_consistency(reference_render, rendered)
            metrics["seconds"] = time.perf_counter() - t0
            metrics["unit_ratio_a"] = state.a
            metrics["expected_a"] = 1.0 / float(scale)
            results[str(scale)] = metrics
            print(json.dumps({"scale": scale, **metrics}, indent=2), flush=True)

        out = {
            "metadata": {
                "scene_chunk": args.scene_chunk,
                "scene": scene_info["scene"],
                "views": args.views,
                "context_indices": scene_info["context_indices"],
                "target_indices": target_info["target_indices"],
                "mode": args.mode,
                "reference_near": 0.5,
                "reference_far": 200.0,
                "native_quality": native_quality,
            },
            "scales": results,
        }
        out_dir = ROOT / "outputs" / "render_gcg"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"depthsplat_{args.mode}_scene{args.scene_chunk}_{args.views}v.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"RESULT_JSON={out_path}", flush=True)
    finally:
        if cleanup is not None:
            cleanup()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene-chunk", type=int, default=0)
    p.add_argument("--mode", choices=["raw", "dimensional"], default="dimensional")
    p.add_argument("--views", type=int, choices=[2, 4, 6], default=2)
    p.add_argument("--scales", type=float, nargs="+", default=[0.1, 0.5, 2.0, 10.0])
    p.add_argument("--render-chunk", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())

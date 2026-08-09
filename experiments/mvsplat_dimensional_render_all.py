#!/usr/bin/env python3
"""All-target image-space Unit-GCG for MVSplat.

MVSplat's projective coarse depth is already unit equivariant. Its learned depth
refiner consumes full-resolution disparity (L^-1) together with dimensionless
image/features and predicts a delta disparity plus a dimensionless density logit.
The dimensional wrapper converts only the disparity channel into the checkpoint
unit and converts only the predicted delta-disparity channel back.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from io import BytesIO
from pathlib import Path

import torch
from einops import rearrange, repeat
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run_mvsplat_gcg as H  # noqa: E402

REF_INV_SPAN = 1.0 / 0.5 - 1.0 / 200.0


class UnitState:
    a: float = 1.0


def install_unit_wrapper(enc, state: UnitState):
    handles = []
    disparity_channel = 3 + enc.cfg.depth_unet_feat_dim
    gpp = enc.cfg.gaussians_per_pixel

    def refine_pre(_module, inputs):
        (x,) = inputs
        y = x.clone()
        y[:, disparity_channel : disparity_channel + 1] /= state.a
        return (y,)

    def disparity_post(_module, _inputs, output):
        y = output.clone()
        y[:, :gpp] *= state.a
        return y

    handles.append(enc.depth_predictor.refine_unet.register_forward_pre_hook(refine_pre))
    handles.append(enc.depth_predictor.to_disparity.register_forward_hook(disparity_post))

    # The cost-volume warp clamps camera-space Z at a fixed 1e-3. Since Z has
    # length exponent +1, convert that reference-unit epsilon into the current
    # world unit: epsilon_current = epsilon_ref / a.
    import src.model.encoder.costvolume.depth_predictor_multiview as depth_module
    original_warp = depth_module.warp_with_pose_depth_candidates

    def dimensional_warp(
        feature1,
        intrinsics,
        pose,
        depth,
        clamp_min_depth=1e-3,
        warp_padding_mode="zeros",
    ):
        return original_warp(
            feature1,
            intrinsics,
            pose,
            depth,
            clamp_min_depth=clamp_min_depth / state.a,
            warp_padding_mode=warp_padding_mode,
        )

    depth_module.warp_with_pose_depth_candidates = dimensional_warp

    def cleanup():
        for handle in handles:
            handle.remove()
        depth_module.warp_with_pose_depth_candidates = original_warp

    return cleanup


def set_state(state: UnitState, context: dict, enabled: bool):
    if not enabled:
        state.a = 1.0
        return
    inv_span = float((1.0 / context["near"] - 1.0 / context["far"]).mean())
    state.a = inv_span / REF_INV_SPAN


def load_target(scene_index: int, views: int):
    root = H.DS / "datasets" / "dl3dv_960p_test_subset" / "test"
    index = json.load(open(root / "index.json"))
    scene = list(index)[scene_index]
    example = torch.load(root / index[scene], map_location="cpu", weights_only=False)[0]
    eval_index = json.load(
        open(H.DS / f"assets/dl3dv_start_0_distance_50_ctx_{views}v_video_0_50.json")
    )
    indices = torch.tensor(eval_index[scene]["target"], dtype=torch.long)
    c2w, K = H.convert_poses(example["cameras"])
    images = torch.stack([H.decode(example["images"][int(i)]) for i in indices])
    images, Kt = H.rescale_and_crop(images, K[indices], (256, 448))
    return scene, {
        "image": images[None],
        "intrinsics": Kt[None],
        "extrinsics": c2w[indices][None],
        "near": torch.full((1, len(indices)), 0.5),
        "far": torch.full((1, len(indices)), 200.0),
        "index": indices[None],
    }


def render_all(gaussians, target: dict, device: torch.device, render_chunk: int):
    from src.model.decoder.cuda_splatting import render_cuda

    outs = []
    h, w = target["image"].shape[-2:]
    n = target["extrinsics"].shape[1]
    for start in range(0, n, render_chunk):
        stop = min(start + render_chunk, n)
        ext = target["extrinsics"][:, start:stop].to(device)
        intr = target["intrinsics"][:, start:stop].to(device)
        near = target["near"][:, start:stop].to(device)
        far = target["far"][:, start:stop].to(device)
        b, v = ext.shape[:2]
        image = render_cuda(
            rearrange(ext, "b v i j -> (b v) i j"),
            rearrange(intr, "b v i j -> (b v) i j"),
            rearrange(near, "b v -> (b v)"),
            rearrange(far, "b v -> (b v)"),
            (h, w),
            torch.zeros((b * v, 3), device=device, dtype=ext.dtype),
            repeat(gaussians.means, "b g c -> (b v) g c", v=v),
            repeat(gaussians.covariances, "b g i j -> (b v) g i j", v=v),
            repeat(gaussians.harmonics, "b g c d -> (b v) g c d", v=v),
            repeat(gaussians.opacities, "b g -> (b v) g", v=v),
            scale_invariant=True,
            use_sh=True,
        )
        outs.append(rearrange(image, "(b v) c h w -> b v c h w", b=b, v=v))
    return torch.cat(outs, dim=1)


def image_metrics(reference: torch.Tensor, candidate: torch.Tensor):
    from src.evaluation.metrics import compute_psnr, compute_ssim

    ref = rearrange(reference.clamp(0, 1), "b v c h w -> (b v) c h w")
    cur = rearrange(candidate.clamp(0, 1), "b v c h w -> (b v) c h w")
    psnr = compute_psnr(ref, cur)
    ssim = compute_ssim(ref, cur)
    mae = (cur - ref).abs().flatten(1).mean(1)
    return {
        "psnr_to_reference_mean": float(psnr.mean()),
        "psnr_to_reference_min": float(psnr.min()),
        "ssim_to_reference_mean": float(ssim.mean()),
        "ssim_to_reference_min": float(ssim.min()),
        "mae_to_reference_mean": float(mae.mean()),
        "mae_to_reference_max": float(mae.max()),
        "num_targets": int(psnr.numel()),
    }


def quality_metrics(gt: torch.Tensor, candidate: torch.Tensor):
    from src.evaluation.metrics import compute_psnr, compute_ssim

    gt = rearrange(gt, "b v c h w -> (b v) c h w")
    cur = rearrange(candidate.clamp(0, 1), "b v c h w -> (b v) c h w")
    return {
        "psnr_mean": float(compute_psnr(gt, cur).mean()),
        "ssim_mean": float(compute_ssim(gt, cur).mean()),
    }


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    scene, context = H.load_context(args.scene_index, args.views)
    target_scene, target = load_target(args.scene_index, args.views)
    assert target_scene == scene

    enc = H.make_encoder(device, args.views)
    state = UnitState()
    cleanup = install_unit_wrapper(enc, state) if args.mode == "dimensional" else None

    def run(x):
        set_state(state, x, args.mode == "dimensional")
        with torch.inference_mode():
            return enc(
                H.todev(x, device),
                global_step=300000,
                deterministic=True,
                scene_names=[scene],
            )

    try:
        g0 = run(context)
        with torch.inference_mode():
            im0 = render_all(g0, target, device, args.render_chunk)
        native_quality = quality_metrics(target["image"].to(device), im0)
        print(json.dumps({
            "event": "reference",
            "mode": args.mode,
            "scene": scene,
            "views": args.views,
            "unit_ratio_a": state.a,
            "native_quality": native_quality,
        }, sort_keys=True), flush=True)

        results = {}
        for s in args.scales:
            xc = H.transform(context, s)
            xt = H.transform(target, s)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            g = run(xc)
            with torch.inference_mode():
                image = render_all(g, xt, device, args.render_chunk)
            torch.cuda.synchronize(device)
            m = image_metrics(im0, image)
            m.update({
                "seconds": time.perf_counter() - t0,
                "unit_ratio_a": state.a,
                "expected_a": 1.0 / s if args.mode == "dimensional" else 1.0,
            })
            results[str(float(s))] = m
            print(json.dumps({"event": "scale", "scale": s, **m}, sort_keys=True), flush=True)

        out = {
            "metadata": {
                "mode": args.mode,
                "scene_index": args.scene_index,
                "scene": scene,
                "views": args.views,
                "context_indices": context["index"].tolist(),
                "target_indices": target["index"].tolist(),
                "native_quality": native_quality,
            },
            "scales": results,
        }
        out_dir = ROOT / "outputs" / "render_gcg"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"mvsplat_{args.mode}_scene{args.scene_index}_{args.views}v.json"
        path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"RESULT_JSON={path}", flush=True)
    finally:
        if cleanup is not None:
            cleanup()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["raw", "dimensional"], default="dimensional")
    p.add_argument("--scene-index", type=int, default=0)
    p.add_argument("--views", type=int, choices=[2, 4, 6], default=2)
    p.add_argument("--scales", type=float, nargs="+", default=[0.1, 0.5, 2.0, 10.0])
    p.add_argument("--render-chunk", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())

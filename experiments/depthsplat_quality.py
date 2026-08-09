#!/usr/bin/env python3
"""Novel-view quality sweep for SoftGauge-wrapped DepthSplat.

The GCG probe establishes consistency. This script asks the orthogonal question:
which canonical camera RMS keeps the released model close to its useful training
regime? It evaluates native DepthSplat and constant target radii with the official
DL3DV target views, Gaussian CUDA renderer, PSNR and SSIM implementation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from einops import rearrange, repeat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.depthsplat_gcg as gcg_probe


def load_target(num_views: int, scene_chunk: int, limit: int | None = None):
    apply_crop_shim_to_views, *_ = gcg_probe.import_depthsplat()
    chunk_path = gcg_probe.SCENE_DIR / f"{scene_chunk:06d}.torch"
    example = torch.load(chunk_path, map_location="cpu", weights_only=False)[0]
    scene_key = example["key"]
    index_path = gcg_probe.DEPTHSPLAT / "assets" / gcg_probe.CONTEXT_INDEX_FILES[num_views]
    official = json.loads(index_path.read_text())[scene_key]
    indices = list(official["target"])
    if limit is not None and limit > 0:
        indices = indices[:limit]

    extrinsics, intrinsics = gcg_probe.convert_poses(example["cameras"])
    target = {
        "extrinsics": extrinsics[indices],
        "intrinsics": intrinsics[indices],
        "image": gcg_probe.decode_images(example["images"], indices),
        "near": torch.full((len(indices),), 0.5, dtype=torch.float32),
        "far": torch.full((len(indices),), 200.0, dtype=torch.float32),
        "index": torch.tensor(indices, dtype=torch.int64),
    }
    target = apply_crop_shim_to_views(target, (256, 448))
    target = {
        key: value.unsqueeze(0) if torch.is_tensor(value) else value
        for key, value in target.items()
    }
    return target, {"scene": scene_key, "target_indices": indices}


def canonicalize_at_radius(context: dict, canonicalizer, target_radius: float):
    if target_radius <= 0:
        raise ValueError("target_radius must be positive")
    images = context["image"]
    features = torch.cat(
        [
            images.mean(dim=(-2, -1)),
            images.std(dim=(-2, -1), unbiased=False),
        ],
        dim=-1,
    )
    centers = context["extrinsics"][..., :3, 3]
    gauge = canonicalizer(centers, features)

    # gauge.scale is the current weighted RMS camera radius L. Dividing by
    # L/rho makes the canonical camera RMS equal the constant rho.
    effective_scale = gauge.scale / float(target_radius)
    out = dict(context)
    out["extrinsics"] = context["extrinsics"].clone()
    out["extrinsics"][..., :3, 3] = (centers - gauge.anchor) / effective_scale
    scale_views = effective_scale.squeeze(-1)
    out["near"] = context["near"] / scale_views
    out["far"] = context["far"] / scale_views
    state = SimpleNamespace(anchor=gauge.anchor, scale=effective_scale)
    return out, state, gauge


def predict_at_radius(model, context: dict, canonicalizer, target_radius: float | None):
    if target_radius is None:
        return gcg_probe.predict(model, context, canonicalizer=None), None
    canonical_context, state, gauge = canonicalize_at_radius(
        context, canonicalizer, target_radius
    )
    prediction = model(canonical_context, global_step=0, deterministic=True)
    prediction = gcg_probe.decanonicalize_prediction(prediction, state)
    info = {
        "native_camera_rms": float(gauge.scale.mean().item()),
        "target_camera_rms": float(target_radius),
        "input_length_scale_to_canonical": float(state.scale.mean().item()),
    }
    return prediction, info


def render_gaussians(gaussians, target: dict, render_chunk: int):
    gcg_probe.import_depthsplat()
    from src.model.decoder.cuda_splatting import render_cuda

    images = []
    total = target["extrinsics"].shape[1]
    h, w = target["image"].shape[-2:]
    for start in range(0, total, render_chunk):
        stop = min(total, start + render_chunk)
        extrinsics = target["extrinsics"][:, start:stop]
        intrinsics = target["intrinsics"][:, start:stop]
        near = target["near"][:, start:stop]
        far = target["far"][:, start:stop]
        b, v = extrinsics.shape[:2]
        rendered = render_cuda(
            rearrange(extrinsics, "b v i j -> (b v) i j"),
            rearrange(intrinsics, "b v i j -> (b v) i j"),
            rearrange(near, "b v -> (b v)"),
            rearrange(far, "b v -> (b v)"),
            (h, w),
            torch.zeros((b * v, 3), dtype=extrinsics.dtype, device=extrinsics.device),
            repeat(gaussians.means, "b g xyz -> (b v) g xyz", v=v),
            repeat(gaussians.covariances, "b g i j -> (b v) g i j", v=v),
            repeat(gaussians.harmonics, "b g c d -> (b v) g c d", v=v),
            repeat(gaussians.opacities, "b g -> (b v) g", v=v),
        )
        images.append(rearrange(rendered, "(b v) c h w -> b v c h w", b=b, v=v))
    return torch.cat(images, dim=1)


def evaluate_images(ground_truth: torch.Tensor, prediction: torch.Tensor):
    gcg_probe.import_depthsplat()
    from src.evaluation.metrics import compute_psnr, compute_ssim

    gt = rearrange(ground_truth, "b v c h w -> (b v) c h w")
    pred = rearrange(prediction, "b v c h w -> (b v) c h w")
    psnr = compute_psnr(gt, pred)
    ssim = compute_ssim(gt, pred)
    return {
        "psnr_mean": float(psnr.mean().item()),
        "psnr_median": float(psnr.median().item()),
        "ssim_mean": float(ssim.mean().item()),
        "ssim_median": float(ssim.median().item()),
        "num_targets": int(psnr.numel()),
        "psnr_per_target": [float(x) for x in psnr.cpu()],
        "ssim_per_target": [float(x) for x in ssim.cpu()],
    }


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    context_cpu, scene_info = gcg_probe.load_context(args.views, args.scene_chunk)
    target_cpu, target_info = load_target(args.views, args.scene_chunk, args.target_limit)
    context = gcg_probe.to_device(context_cpu, device)
    target = gcg_probe.to_device(target_cpu, device)

    model = gcg_probe.make_encoder(train_depth_only=False).eval().to(device)
    softgauge = gcg_probe.load_local_softgauge_module()
    canonicalizer = gcg_probe.make_softgauge_canonicalizer(softgauge, device)

    candidates: list[tuple[str, float | None]] = [("native", None)]
    for radius in args.radii:
        candidates.append((f"softgauge_r{radius:g}", float(radius)))

    results = {}
    for name, radius in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            prediction, gauge_info = predict_at_radius(
                model, context, canonicalizer, radius
            )
            torch.cuda.synchronize(device)
            infer_seconds = time.perf_counter() - t0

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            rendered = render_gaussians(
                prediction["gaussians"], target, args.render_chunk
            ).clamp(0, 1)
            torch.cuda.synchronize(device)
            render_seconds = time.perf_counter() - t0

        metrics = evaluate_images(target["image"], rendered)
        results[name] = {
            "radius": radius,
            "gauge": gauge_info,
            "infer_seconds": infer_seconds,
            "render_seconds": render_seconds,
            "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            **metrics,
        }
        print(json.dumps({name: results[name]}, indent=2), flush=True)
        del prediction, rendered

    out = {
        "metadata": {
            "scene_chunk": args.scene_chunk,
            "views": args.views,
            "scene": scene_info,
            "targets": target_info,
            "image_shape": list(target["image"].shape),
            "radii": args.radii,
        },
        "results": results,
    }
    out_dir = ROOT / "outputs" / "quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"depthsplat_dl3dv_scene{args.scene_chunk}_{args.views}v_radius_sweep.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RESULT_JSON={out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene-chunk", type=int, default=0)
    p.add_argument("--views", type=int, choices=[2, 4, 6], default=2)
    p.add_argument("--radii", type=float, nargs="+", default=[1.0, 2.0, 2.7, 3.0, 4.0])
    p.add_argument("--target-limit", type=int, default=12)
    p.add_argument("--render-chunk", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())

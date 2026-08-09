#!/usr/bin/env python3
"""Stage-0 gauge-consistency probe for the released DepthSplat DL3DV model.

This script does not modify the DepthSplat baseline. It constructs the official
DINOv2 architecture from a vendored checkout with pretrained=False, then loads
all actual weights from the released DepthSplat checkpoint.

The physical input is held fixed while the world coordinate frame is changed by
x' = s R x + t. Images/intrinsics stay fixed; C2W extrinsics and near/far bounds
are reparameterized. Predictions are mapped back to the reference gauge before
comparison.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from io import BytesIO
from pathlib import Path

import torch
from einops import rearrange, repeat
from PIL import Image
from torchvision.transforms import ToTensor


ROOT = Path(__file__).resolve().parents[1]
DEPTHSPLAT = ROOT / "third_party" / "depthsplat"
DINOV2 = ROOT / "third_party" / "dinov2"
CHECKPOINT = DEPTHSPLAT / "pretrained" / "depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth"
SCENE_DIR = ROOT / "external_data" / "depthsplat" / "dl3dv_960p_test_subset" / "test"
CONTEXT_INDEX_FILES = {
    2: "dl3dv_start_0_distance_50_ctx_2v_video_0_50.json",
    4: "dl3dv_start_0_distance_50_ctx_4v_video_0_50.json",
    6: "dl3dv_start_0_distance_50_ctx_6v_video_0_50.json",
}


def load_local_module(module_name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_local_gcg_module():
    return load_local_module("softgauge_gcg", "src/gcg.py")


def load_local_softgauge_module():
    return load_local_module("softgauge_core", "src/softgauge.py")


def install_offline_dinov2_hub() -> None:
    """Intercept DepthSplat's hard-coded hub call and build DINOv2 offline."""

    original_hub_load = torch.hub.load

    def local_hub_load(repo_or_dir, model, *args, **kwargs):
        if str(repo_or_dir) == "facebookresearch/dinov2":
            kwargs.pop("source", None)
            kwargs["pretrained"] = False
            return original_hub_load(
                str(DINOV2), model, *args, source="local", **kwargs
            )
        return original_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = local_hub_load


def import_depthsplat():
    # DepthSplat itself is a top-level package named `src`, so put its checkout
    # first on sys.path only after loading our local GCG module under another name.
    sys.path.insert(0, str(DEPTHSPLAT))
    install_offline_dinov2_hub()

    from src.dataset.shims.crop_shim import apply_crop_shim_to_views
    from src.model.encoder.common.gaussian_adapter import GaussianAdapterCfg
    from src.model.encoder.encoder_depthsplat import EncoderDepthSplat, EncoderDepthSplatCfg
    from src.model.encoder.visualization.encoder_visualizer_depthsplat_cfg import (
        EncoderVisualizerDepthSplatCfg,
    )

    return (
        apply_crop_shim_to_views,
        GaussianAdapterCfg,
        EncoderDepthSplat,
        EncoderDepthSplatCfg,
        EncoderVisualizerDepthSplatCfg,
    )


def make_encoder(train_depth_only: bool):
    (
        _,
        GaussianAdapterCfg,
        EncoderDepthSplat,
        EncoderDepthSplatCfg,
        EncoderVisualizerDepthSplatCfg,
    ) = import_depthsplat()

    # Exact config/model/encoder/depthsplat.yaml plus config/experiment/dl3dv.yaml
    # and the released evaluation overrides from README.md (num_scales=2,
    # lowest_feature_resolution=8, monodepth_vit_type=vitb).
    cfg = EncoderDepthSplatCfg(
        name="depthsplat",
        d_feature=128,
        num_depth_candidates=128,
        num_surfaces=1,
        visualizer=EncoderVisualizerDepthSplatCfg(
            num_samples=8, min_resolution=256, export_ply=False
        ),
        gaussian_adapter=GaussianAdapterCfg(
            gaussian_scale_min=1e-10, gaussian_scale_max=3.0, sh_degree=2
        ),
        gaussians_per_pixel=1,
        unimatch_weights_path="pretrained/gmdepth-scale1-resumeflowthings-scannet-5d9d7964.pth",
        downscale_factor=4,
        shim_patch_size=16,
        multiview_trans_attn_split=2,
        costvolume_unet_feat_dim=128,
        costvolume_unet_channel_mult=[1, 1, 1],
        costvolume_unet_attn_res=[4],
        depth_unet_feat_dim=32,
        depth_unet_attn_res=[16],
        depth_unet_channel_mult=[1, 1, 1, 1, 1],
        num_scales=2,
        upsample_factor=4,
        lowest_feature_resolution=8,
        depth_unet_channels=128,
        grid_sample_disable_cudnn=False,
        large_gaussian_head=False,
        color_large_unet=False,
        init_sh_input_img=True,
        feature_upsampler_channels=64,
        gaussian_regressor_channels=64,
        # We only need the final prediction. Disabling duplicated intermediate
        # outputs changes packaging after the final depth prediction, not inference.
        supervise_intermediate_depth=False,
        return_depth=True,
        train_depth_only=train_depth_only,
        monodepth_vit_type="vitb",
        local_mv_match=2,
    )
    model = EncoderDepthSplat(cfg)

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"]
    if train_depth_only:
        state = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.depth_predictor.")
        }
    else:
        state = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
    result = model.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    return model


def convert_poses(poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b = poses.shape[0]
    intrinsics = repeat(torch.eye(3, dtype=torch.float32), "h w -> b h w", b=b).clone()
    fx, fy, cx, cy = poses[:, :4].T
    intrinsics[:, 0, 0] = fx
    intrinsics[:, 1, 1] = fy
    intrinsics[:, 0, 2] = cx
    intrinsics[:, 1, 2] = cy

    w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
    w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
    return w2c.inverse(), intrinsics


def decode_images(encoded_images, indices: list[int]) -> torch.Tensor:
    to_tensor = ToTensor()
    images = []
    for index in indices:
        raw = encoded_images[index]
        image = Image.open(BytesIO(raw.numpy().tobytes()))
        images.append(to_tensor(image))
    return torch.stack(images)


def load_context(num_views: int, scene_chunk: int) -> tuple[dict, dict]:
    apply_crop_shim_to_views, *_ = import_depthsplat()
    chunk_path = SCENE_DIR / f"{scene_chunk:06d}.torch"
    example = torch.load(chunk_path, map_location="cpu", weights_only=False)[0]
    scene_key = example["key"]
    index_path = DEPTHSPLAT / "assets" / CONTEXT_INDEX_FILES[num_views]
    official_index = json.loads(index_path.read_text())
    if scene_key not in official_index:
        raise RuntimeError(f"scene {scene_key} missing from {index_path.name}")
    indices = official_index[scene_key]["context"]
    extrinsics, intrinsics = convert_poses(example["cameras"])
    context = {
        "extrinsics": extrinsics[indices],
        "intrinsics": intrinsics[indices],
        "image": decode_images(example["images"], indices),
        "near": torch.full((num_views,), 0.5, dtype=torch.float32),
        "far": torch.full((num_views,), 200.0, dtype=torch.float32),
        "index": torch.tensor(indices, dtype=torch.int64),
    }
    context = apply_crop_shim_to_views(context, (256, 448))
    context = {
        key: value.unsqueeze(0) if torch.is_tensor(value) else value
        for key, value in context.items()
    }
    centers = context["extrinsics"][0, :, :3, 3]
    scene_info = {
        "scene": scene_key,
        "scene_chunk": scene_chunk,
        "context_indices": indices,
        "context_baseline_max": float(torch.cdist(centers, centers).max().item()),
        "image_shape": list(context["image"].shape),
    }
    return context, scene_info


def to_device(context: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in context.items()
    }


def make_gauges(gcg, device, dtype, baseline: float):
    I = torch.eye(3, device=device, dtype=dtype)
    z = torch.zeros(3, device=device, dtype=dtype)
    axis = torch.tensor([1.0, 2.0, -0.5], device=device, dtype=dtype)
    R = gcg.axis_angle_rotation(axis, math.radians(37.0))
    t1 = baseline * torch.tensor([0.8, -0.5, 0.3], device=device, dtype=dtype)
    t100 = baseline * torch.tensor([80.0, -50.0, 30.0], device=device, dtype=dtype)

    def G(scale=1.0, rotation=I, translation=z):
        return gcg.SimilarityGauge(
            scale=torch.tensor(float(scale), device=device, dtype=dtype),
            rotation=rotation,
            translation=translation,
        )

    return {
        "translation_1r": G(translation=t1),
        "translation_100r": G(translation=t100),
        "rotation_37deg": G(rotation=R),
        "scale_0.1": G(scale=0.1),
        "scale_0.5": G(scale=0.5),
        "scale_2": G(scale=2.0),
        "scale_10": G(scale=10.0),
        "sim3_scale3.7_rot37_trans1r": G(scale=3.7, rotation=R, translation=t1),
    }


def summarize_depth(reference, transformed, gauge, gcg):
    metrics = gcg.depth_gcg(reference, transformed, gauge)
    ref = reference.float()
    back = gcg.undo_gauge_depth(transformed, gauge).float()
    metrics["reference_mean"] = float(ref.mean().item())
    metrics["reference_median"] = float(ref.median().item())
    metrics["backtransformed_mean"] = float(back.mean().item())
    return metrics


def make_softgauge_canonicalizer(softgauge, device):
    # Six gauge-invariant image statistics per view (RGB mean + std) are enough
    # for a valid content-conditioned weighting interface. For this Stage-0
    # test, initialize the final weight logits to zero so the canonicalizer is
    # the deterministic uniform barycenter/RMS gauge fix. The network remains
    # trainable for later learned weighting experiments.
    canonicalizer = softgauge.SoftGaugeCanonicalizer(
        feature_dim=6,
        hidden_dim=32,
        learn_scale_multiplier=True,
    ).to(device).eval()
    with torch.no_grad():
        canonicalizer.weight_net[-1].weight.zero_()
        canonicalizer.weight_net[-1].bias.zero_()
    return canonicalizer


def canonicalize_context(context: dict, canonicalizer):
    images = context["image"]
    means = images.mean(dim=(-2, -1))
    stds = images.std(dim=(-2, -1), unbiased=False)
    view_features = torch.cat([means, stds], dim=-1)
    centers = context["extrinsics"][..., :3, 3]
    gauge = canonicalizer(centers, view_features)

    out = dict(context)
    out["extrinsics"] = context["extrinsics"].clone()
    out["extrinsics"][..., :3, 3] = (centers - gauge.anchor) / gauge.scale
    scale_views = gauge.scale.squeeze(-1)  # [B,1]
    out["near"] = context["near"] / scale_views
    out["far"] = context["far"] / scale_views
    return out, gauge


def decanonicalize_prediction(prediction: dict, gauge):
    out = dict(prediction)
    scale_depth = gauge.scale.unsqueeze(-1)  # [B,1,1,1]
    out["depths"] = prediction["depths"] * scale_depth
    gaussians = prediction["gaussians"]
    if gaussians is not None:
        scale_points = gauge.scale  # [B,1,1]
        scale_cov = gauge.scale.unsqueeze(-1)  # [B,1,1,1]
        out["gaussians"] = type(gaussians)(
            means=gaussians.means * scale_points + gauge.anchor,
            covariances=gaussians.covariances * scale_cov.square(),
            harmonics=gaussians.harmonics,
            opacities=gaussians.opacities,
        )
    return out


def predict(model, context: dict, canonicalizer=None):
    if canonicalizer is None:
        return model(context, global_step=0, deterministic=True)
    canonical_context, gauge = canonicalize_context(context, canonicalizer)
    prediction = model(canonical_context, global_step=0, deterministic=True)
    return decanonicalize_prediction(prediction, gauge)


def install_ablation(model, ablation: str) -> None:
    if ablation == "none":
        return
    if ablation == "zero_upsampler_residual":
        upsampler = model.depth_predictor.upsampler

        def zero_residual(*args, **kwargs):
            depth = kwargs.get("depth")
            if depth is None:
                raise RuntimeError("expected DPT upsampler depth keyword")
            factor = model.depth_predictor.upsample_factor
            return torch.zeros(
                depth.shape[0],
                1,
                depth.shape[-2] * factor,
                depth.shape[-1] * factor,
                device=depth.device,
                dtype=depth.dtype,
            )

        upsampler.forward = zero_residual
        return
    raise ValueError(f"unknown ablation: {ablation}")


def run(args):
    gcg = load_local_gcg_module()
    softgauge = load_local_softgauge_module()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the released base model probe")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    context_cpu, scene_info = load_context(args.views, args.scene_chunk)
    context = to_device(context_cpu, device)
    model = make_encoder(train_depth_only=(args.mode == "depth")).eval().to(device)
    install_ablation(model, args.ablation)
    canonicalizer = (
        make_softgauge_canonicalizer(softgauge, device)
        if args.canonicalize_camera_gauge
        else None
    )

    load_info = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256_prefix": "02c7b19d",
        "mode": args.mode,
        "ablation": args.ablation,
        "canonicalize_camera_gauge": args.canonicalize_camera_gauge,
        "views": args.views,
        "device": str(device),
        "dtype": "float32",
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "scene": scene_info,
    }

    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        reference = predict(model, context, canonicalizer)
        torch.cuda.synchronize(device)
        ref_seconds = time.perf_counter() - t0

    ref_depth = reference["depths"]
    ref_gaussians = reference["gaussians"]
    load_info["reference_seconds"] = ref_seconds
    load_info["peak_memory_gib_after_reference"] = torch.cuda.max_memory_allocated(device) / 2**30
    load_info["depth_shape"] = list(ref_depth.shape)
    if ref_gaussians is not None:
        load_info["gaussian_count"] = int(ref_gaussians.means.shape[1])

    gauges = make_gauges(
        gcg,
        device,
        context["extrinsics"].dtype,
        scene_info["context_baseline_max"],
    )
    if args.gauges != "all":
        requested = [name.strip() for name in args.gauges.split(",") if name.strip()]
        unknown = sorted(set(requested) - set(gauges))
        if unknown:
            raise ValueError(f"unknown gauges: {unknown}; available={sorted(gauges)}")
        gauges = {name: gauges[name] for name in requested}
    load_info["gauge_names"] = list(gauges)
    results = {}
    for name, gauge in gauges.items():
        transformed_context = gcg.apply_gauge_to_context(context, gauge)
        with torch.inference_mode():
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            prediction = predict(model, transformed_context, canonicalizer)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0

        item = {
            "seconds": elapsed,
            "scale": float(gauge.scale.item()),
            "translation_norm": float(gauge.translation.norm().item()),
            "depth": summarize_depth(ref_depth, prediction["depths"], gauge, gcg),
        }
        if ref_gaussians is not None:
            item["gaussian_geometry"] = gcg.gaussian_geometry_gcg(
                ref_gaussians.means,
                ref_gaussians.covariances,
                prediction["gaussians"].means,
                prediction["gaussians"].covariances,
                gauge,
            )
            item["opacity"] = gcg.scalar_field_gcg(
                ref_gaussians.opacities,
                prediction["gaussians"].opacities,
            )
        results[name] = item
        print(json.dumps({name: item}, indent=2), flush=True)
        del transformed_context, prediction
        torch.cuda.empty_cache()

    out = {"metadata": load_info, "gauges": results}
    out_dir = ROOT / "outputs" / "gcg"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix_parts = []
    if args.ablation != "none":
        suffix_parts.append(args.ablation)
    if args.canonicalize_camera_gauge:
        suffix_parts.append("softgauge")
    suffix = "" if not suffix_parts else "_" + "_".join(suffix_parts)
    out_path = out_dir / f"depthsplat_dl3dv_scene{args.scene_chunk}_{args.views}v_{args.mode}{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RESULT_JSON={out_path}", flush=True)
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--views", type=int, choices=sorted(CONTEXT_INDEX_FILES), default=2)
    p.add_argument("--scene-chunk", type=int, default=0)
    p.add_argument("--mode", choices=["depth", "full"], default="depth")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--ablation",
        choices=["none", "zero_upsampler_residual"],
        default="none",
    )
    p.add_argument("--canonicalize-camera-gauge", action="store_true")
    p.add_argument(
        "--gauges",
        default="all",
        help="Comma-separated gauge names or 'all'.",
    )
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

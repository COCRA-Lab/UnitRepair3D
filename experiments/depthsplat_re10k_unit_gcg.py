#!/usr/bin/env python3
"""Cross-dataset Unit-GCG on the released DepthSplat RE10K base checkpoint.

Uses the official 256x256 base checkpoint and the official two-scene preprocessed
RE10K 720p test subset. The evaluation index supplies two context and three target
views per scene. The dimensional retrofit is identical in principle to the DL3DV
experiment, but its checkpoint reference unit is RE10K's near/far = 0.5/100.
"""
from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.depthsplat_gcg as G
import experiments.depthsplat_quality as Q
import experiments.depthsplat_dimensional_render_all as D
from src.reconstruction_contracts import full_depthsplat_plan
from src.unit_repair import install_repair

DEPTHSPLAT = ROOT / "third_party" / "depthsplat"
DINOV2 = ROOT / "third_party" / "dinov2"
DATA = ROOT / "external_data" / "depthsplat" / "re10k_720p_test_subset" / "test"
CHECKPOINT = DEPTHSPLAT / "pretrained" / "depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth"
EVAL_INDEX = DEPTHSPLAT / "assets" / "evaluation_index_re10k.json"
REFERENCE_NEAR = 0.5
REFERENCE_FAR = 100.0
REFERENCE_INV_SPAN = 1.0 / REFERENCE_NEAR - 1.0 / REFERENCE_FAR


def make_encoder():
    (
        _,
        GaussianAdapterCfg,
        EncoderDepthSplat,
        EncoderDepthSplatCfg,
        EncoderVisualizerDepthSplatCfg,
    ) = G.import_depthsplat()
    # Exact README-published RE10K base overrides on top of experiment/re10k.yaml.
    cfg = EncoderDepthSplatCfg(
        name="depthsplat",
        d_feature=128,
        num_depth_candidates=128,
        num_surfaces=1,
        visualizer=EncoderVisualizerDepthSplatCfg(8, 256, False),
        gaussian_adapter=GaussianAdapterCfg(1e-10, 3.0, 2),
        gaussians_per_pixel=1,
        unimatch_weights_path=None,
        downscale_factor=4,
        shim_patch_size=4,
        multiview_trans_attn_split=2,
        costvolume_unet_feat_dim=128,
        costvolume_unet_channel_mult=[1, 1, 1],
        costvolume_unet_attn_res=[4],
        depth_unet_feat_dim=32,
        depth_unet_attn_res=[16],
        depth_unet_channel_mult=[1, 1, 1, 1, 1],
        num_scales=2,
        upsample_factor=2,
        lowest_feature_resolution=4,
        depth_unet_channels=128,
        grid_sample_disable_cudnn=False,
        large_gaussian_head=False,
        color_large_unet=False,
        init_sh_input_img=True,
        feature_upsampler_channels=64,
        gaussian_regressor_channels=64,
        supervise_intermediate_depth=False,
        return_depth=True,
        train_depth_only=False,
        monodepth_vit_type="vitb",
        local_mv_match=2,
    )
    model = EncoderDepthSplat(cfg)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"]
    state = {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")}
    result = model.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    return model


def decode(raw: torch.Tensor) -> torch.Tensor:
    return ToTensor()(Image.open(BytesIO(raw.numpy().tobytes())).convert("RGB"))


def load_scene(scene_index: int):
    apply_crop_shim_to_views, *_ = G.import_depthsplat()
    index = json.loads((DATA / "index.json").read_text())
    keys = list(index)
    scene = keys[scene_index]
    example = torch.load(DATA / index[scene], map_location="cpu", weights_only=False)[0]
    assert example["key"] == scene
    evaluation = json.loads(EVAL_INDEX.read_text())[scene]
    extrinsics, intrinsics = G.convert_poses(example["cameras"])

    def views(indices):
        indices = list(indices)
        out = {
            "extrinsics": extrinsics[indices],
            "intrinsics": intrinsics[indices],
            "image": torch.stack([decode(example["images"][i]) for i in indices]),
            "near": torch.full((len(indices),), REFERENCE_NEAR, dtype=torch.float32),
            "far": torch.full((len(indices),), REFERENCE_FAR, dtype=torch.float32),
            "index": torch.tensor(indices, dtype=torch.int64),
        }
        out = apply_crop_shim_to_views(out, (256, 256))
        return {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in out.items()}

    return scene, views(evaluation["context"]), views(evaluation["target"])


def set_unit_state(state: D.GaugeState, context: dict, enabled: bool):
    if not enabled:
        state.a = 1.0
        return
    inv_span = float((context["near"].reciprocal() - context["far"].reciprocal()).mean())
    state.a = inv_span / REFERENCE_INV_SPAN


def pure_scale(gcg, s: float, context: dict):
    device = context["extrinsics"].device
    dtype = context["extrinsics"].dtype
    return gcg.SimilarityGauge(
        scale=torch.tensor(s, device=device, dtype=dtype),
        rotation=torch.eye(3, device=device, dtype=dtype),
        translation=torch.zeros(3, device=device, dtype=dtype),
    )


def image_consistency(reference: torch.Tensor, candidate: torch.Tensor):
    return D.image_consistency(reference, candidate)


def run_one(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    gcg = G.load_local_gcg_module()

    scene, context_cpu, target_cpu = load_scene(args.scene_index)
    context = G.to_device(context_cpu, device)
    target = G.to_device(target_cpu, device)
    model = make_encoder().eval().to(device)
    state = D.GaugeState()
    if args.mode == "dimensional":
        cleanup = D.install_dimensional_adapter(model, state)
    elif args.mode == "compiled":
        installed = install_repair(model, full_depthsplat_plan(model), lambda: state.a)
        cleanup = installed.close
    else:
        cleanup = None

    def predict(x):
        set_unit_state(state, x, args.mode in ("dimensional", "compiled"))
        with torch.inference_mode():
            return model(x, global_step=0, deterministic=True)

    try:
        reference = predict(context)
        with torch.inference_mode():
            reference_render = Q.render_gaussians(reference["gaussians"], target, args.render_chunk)
        native_quality = Q.evaluate_images(target["image"], reference_render.clamp(0, 1))
        print(json.dumps({
            "event": "reference",
            "mode": args.mode,
            "scene": scene,
            "context_indices": context["index"].tolist(),
            "target_indices": target["index"].tolist(),
            "native_psnr": native_quality["psnr_mean"],
            "native_ssim": native_quality["ssim_mean"],
            "unit_ratio_a": state.a,
        }, sort_keys=True), flush=True)

        results = {}
        for s in args.scales:
            gauge = pure_scale(gcg, s, context)
            context_s = gcg.apply_gauge_to_context(context, gauge)
            target_s = gcg.apply_gauge_to_context(target, gauge)
            pred = predict(context_s)
            with torch.inference_mode():
                render_s = Q.render_gaussians(pred["gaussians"], target_s, args.render_chunk)
            metrics = image_consistency(reference_render, render_s)
            metrics.update({
                "unit_ratio_a": state.a,
                "expected_a": 1.0 / s if args.mode in ("dimensional", "compiled") else 1.0,
                "depth_relative_mae": gcg.depth_gcg(reference["depths"], pred["depths"], gauge)["relative_mae"],
                "cov_relative_mae": gcg.gaussian_geometry_gcg(
                    reference["gaussians"].means,
                    reference["gaussians"].covariances,
                    pred["gaussians"].means,
                    pred["gaussians"].covariances,
                    gauge,
                )["cov_relative_mae"],
            })
            results[str(float(s))] = metrics
            print(json.dumps({"event": "scale", "scale": s, **metrics}, sort_keys=True), flush=True)

        out = {
            "metadata": {
                "dataset": "re10k_720p_test_subset",
                "mode": args.mode,
                "scene_index": args.scene_index,
                "scene": scene,
                "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
                "checkpoint_sha256": "ca7b679526afd99773d7842958bd09234191b7561d31c1ee395c5a258ab17e10",
                "reference_near": REFERENCE_NEAR,
                "reference_far": REFERENCE_FAR,
                "context_indices": context["index"].tolist(),
                "target_indices": target["index"].tolist(),
                "native_quality": native_quality,
            },
            "scales": results,
        }
        out_dir = ROOT / "outputs" / "render_gcg"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"depthsplat_re10k_{args.mode}_scene{args.scene_index}_2v.json"
        path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"RESULT_JSON={path}", flush=True)
    finally:
        if cleanup is not None:
            cleanup()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["raw", "dimensional", "compiled"], default="dimensional")
    p.add_argument("--scene-index", type=int, choices=[0, 1], default=0)
    p.add_argument("--scales", type=float, nargs="+", default=[0.1, 0.5, 2.0, 10.0])
    p.add_argument("--render-chunk", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    run_one(parse_args())

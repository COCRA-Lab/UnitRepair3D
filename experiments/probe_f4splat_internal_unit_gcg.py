#!/usr/bin/env python3
"""Internal length-unit Gauge Consistency Gap for pose-free F4Splat.

F4Splat predicts its own cameras/point geometry, so there is no external camera
unit to perturb. Instead we intervene exactly at the backbone -> Gaussian-head
boundary: multiply every predicted 3D point and camera translation by s while
leaving images, visual features, densification scores, and raw Gaussian-head
features unchanged. This is an equivalent reparameterization of the backbone's
internal world gauge.

The released encoder postprocess predicts Gaussian scales as

    0.001 * softplus(raw_scale), clamped at 0.3,

which is an absolute world-length parameterization. The unit-consistent repair
therefore multiplies these scales by the same s after the frozen head. We compare
raw and repaired geometry/rendering against the reference scene.
"""
from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
F4 = ROOT / "third_party" / "f4splat"
MODEL_DIR = F4 / "hub" / "f4splat" / "re10k-2view"
SCENE_DIR = ROOT / "external_data" / "depthsplat" / "dl3dv_960p_test_subset" / "test"
CONTEXT = {0: [7, 49], 1: [0, 49]}

sys.path.insert(0, str(F4))


def decode_image(raw: torch.Tensor) -> torch.Tensor:
    image = Image.open(BytesIO(raw.numpy().tobytes())).convert("RGB")
    return pil_to_tensor(image).float() / 255.0


def load_images(scene_chunk: int) -> torch.Tensor:
    example = torch.load(
        SCENE_DIR / f"{scene_chunk:06d}.torch",
        map_location="cpu",
        weights_only=False,
    )[0]
    images = torch.stack([decode_image(example["images"][i]) for i in CONTEXT[scene_chunk]])
    # Match the released RE10K 2-view Hub configuration.
    images = F.interpolate(images, size=(256, 256), mode="bilinear", align_corners=False)
    return images


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.sqrt((candidate.float() - reference.float()).square().mean())
    den = torch.sqrt(reference.float().square().mean()).clamp_min(1e-12)
    return float((num / den).item())


def psnr(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    mse = (candidate.float() - reference.float()).square().mean().clamp_min(1e-12)
    return float((-10.0 * torch.log10(mse)).item())


def mae(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float((candidate.float() - reference.float()).abs().mean().item())


def scaled_encoded(encoded, scale: float):
    from src.model.f4splat_hub import F4SplatEncodedContext

    original_point_fn = encoded.point_fn

    def point_fn(feat, *args, **kwargs):
        return original_point_fn(feat, *args, **kwargs) * scale

    backbone_outputs = dict(encoded.backbone_outputs)
    extrinsics_w2c = backbone_outputs["extrinsics_w2c"].clone()
    # For w2c=[R,t], scaling c2w camera centers by s scales t=-R c by s.
    extrinsics_w2c[..., :3, 3] *= scale
    backbone_outputs["extrinsics_w2c"] = extrinsics_w2c

    return F4SplatEncodedContext(
        features=encoded.features,
        backbone_outputs=backbone_outputs,
        point_fn=point_fn,
        gs_params_fn=encoded.gs_params_fn,
        densification_score_chunk=encoded.densification_score_chunk,
        threshold_maps=encoded.threshold_maps,
        num_gs_maps=encoded.num_gs_maps,
        image_shape=encoded.image_shape,
        num_views=encoded.num_views,
    )


def repair_scene_scales(scene, scale: float):
    from src.model.f4splat_hub import F4SplatScene
    from src.model.types import Gaussians_b

    gaussians = []
    for g in scene.gaussians:
        gaussians.append(
            Gaussians_b(
                means=g.means,
                harmonics=g.harmonics,
                opacities=g.opacities,
                scales=g.scales * scale,
                rotations=g.rotations,
            )
        )
    return F4SplatScene(
        gaussians=gaussians,
        backbone_outputs=scene.backbone_outputs,
        context_c2w=scene.context_c2w,
        context_intrinsics=scene.context_intrinsics,
        budget_ratio=scene.budget_ratio,
        budget_count=scene.budget_count,
        threshold=scene.threshold,
        image_shape=scene.image_shape,
    )


def render(model, scene, target_c2w, target_intrinsics, unit_scale: float):
    b, v = target_c2w.shape[:2]
    near = torch.full(
        (b, v), model.near * unit_scale, device=target_c2w.device, dtype=target_c2w.dtype
    )
    far = torch.full(
        (b, v), model.far * unit_scale, device=target_c2w.device, dtype=target_c2w.dtype
    )
    output, _, _, _ = model.decoder.forward(
        scene.gaussians,
        target_c2w,
        target_intrinsics,
        near,
        far,
        scene.image_shape,
        return_depth=False,
    )
    return output.color


def main(args):
    from src.model.f4splat_hub import F4SplatHubModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if not (MODEL_DIR / "model.safetensors").exists():
        raise FileNotFoundError(MODEL_DIR / "model.safetensors")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    model = F4SplatHubModel.from_pretrained(str(MODEL_DIR), token=None).eval().to(device)
    images = load_images(args.scene_chunk).to(device)

    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)
        scene0 = model.gaussians_from_encoded(encoded, budget_ratio=args.budget_ratio)
        target0, intr0 = model.make_trajectory(
            scene0, num_frames=args.num_frames, trajectory="interpolate"
        )
        render0 = render(model, scene0, target0, intr0, unit_scale=1.0)

    g0 = scene0.gaussians[0]
    print(
        json.dumps(
            {
                "event": "reference",
                "scene_chunk": args.scene_chunk,
                "num_gaussians": int(g0.means.shape[0]),
                "budget_count": scene0.budget_count,
                "mean_norm": float(g0.means.float().norm(dim=-1).mean()),
                "scale_mean": float(g0.scales.float().mean()),
                "camera_rms": float(
                    torch.sqrt(
                        (
                            scene0.context_c2w[..., :3, 3]
                            - scene0.context_c2w[..., :3, 3].mean(dim=1, keepdim=True)
                        )
                        .square()
                        .sum(dim=-1)
                        .mean()
                    )
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    results = {}
    for scale in args.scales:
        with torch.inference_mode():
            enc_s = scaled_encoded(encoded, scale)
            scene_raw = model.gaussians_from_encoded(enc_s, budget_ratio=args.budget_ratio)
            target_s, intr_s = model.make_trajectory(
                scene_raw, num_frames=args.num_frames, trajectory="interpolate"
            )
            image_raw = render(model, scene_raw, target_s, intr_s, unit_scale=scale)
            scene_fix = repair_scene_scales(scene_raw, scale)
            image_fix = render(model, scene_fix, target_s, intr_s, unit_scale=scale)

        g = scene_raw.gaussians[0]
        gf = scene_fix.gaussians[0]
        item = {
            "scale": scale,
            "means_rel_l2_after_undo": rel_l2(g.means / scale, g0.means),
            "raw_scales_rel_l2_after_undo": rel_l2(g.scales / scale, g0.scales),
            "fixed_scales_rel_l2_after_undo": rel_l2(gf.scales / scale, g0.scales),
            "opacity_rel_l2": rel_l2(g.opacities, g0.opacities),
            "harmonics_rel_l2": rel_l2(g.harmonics, g0.harmonics),
            "target_translation_rel_l2_after_undo": rel_l2(
                target_s[..., :3, 3] / scale, target0[..., :3, 3]
            ),
            "raw_render_psnr_to_reference": psnr(image_raw, render0),
            "raw_render_mae_to_reference": mae(image_raw, render0),
            "fixed_render_psnr_to_reference": psnr(image_fix, render0),
            "fixed_render_mae_to_reference": mae(image_fix, render0),
        }
        results[str(scale)] = item
        print(json.dumps({"event": "scale", **item}, sort_keys=True), flush=True)

    out = {
        "metadata": {
            "scene_chunk": args.scene_chunk,
            "budget_ratio": args.budget_ratio,
            "num_frames": args.num_frames,
            "model_dir": str(MODEL_DIR.relative_to(ROOT)),
            "protocol": "internal backbone geometry gauge",
        },
        "scales": results,
    }
    out_dir = ROOT / "outputs" / "internal_gcg"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"f4splat_scene{args.scene_chunk}_2v.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RESULT_JSON={path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene-chunk", type=int, choices=[0, 1], default=0)
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    p.add_argument("--budget-ratio", type=float, default=0.25)
    p.add_argument("--num-frames", type=int, default=24)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())

"""End-to-end RGB gauge-consistency probe on the official DepthSplat DL3DV split.

The test uses the repository's 2-context/4-target evaluation indices. We render
an unchanged pretrained DepthSplat prediction in the target cameras, then apply
a mathematically equivalent global change of world unit to *both* context and
target cameras. Ground-truth RGB is unchanged by this reparameterization.

We compare vanilla DepthSplat with the zero-training unit-equivariant adapter
whose scale statistic is the metric near bound (nominal DL3DV near=0.5).
Nominally the adapter factor is exactly one, so it cannot change baseline image
quality; under x' = s x it only enforces the physical exponents of dimensional
neural channels and Gaussian covariance.
"""
from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import torch
from einops import rearrange
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "third_party/depthsplat"
sys.path.insert(0, str(ROOT / "experiments"))
from run_depthsplat_gcg import (  # noqa: E402
    convert_poses,
    decode,
    make_encoder,
    todev,
    transform,
)
from probe_unit_equivariant_adapter import UnitAdapterHooks  # noqa: E402

sys.path.insert(0, str(DS))
from src.dataset.shims.crop_shim import rescale_and_crop  # noqa: E402
from src.evaluation.metrics import compute_psnr, compute_ssim  # noqa: E402
from src.model.decoder.decoder_splatting_cuda import (  # noqa: E402
    DecoderSplattingCUDA,
    DecoderSplattingCUDACfg,
)


def load_eval_scene(scene_index: int):
    root = DS / "datasets/dl3dv_960p_test_subset/test"
    index = json.load(open(root / "index.json"))
    scene = list(index)[scene_index]
    ex = torch.load(root / index[scene], map_location="cpu")[0]
    split = json.load(open(DS / "assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json"))[scene]
    c_idx = torch.tensor(split["context"], dtype=torch.long)
    t_idx = torch.tensor(split["target"], dtype=torch.long)

    c2w, intr = convert_poses(ex["cameras"])

    def make_views(indices: torch.Tensor, with_images: bool):
        imgs = torch.stack([decode(ex["images"][int(i)]) for i in indices])
        imgs, K = rescale_and_crop(imgs, intr[indices], (256, 448), depths=None)
        out = {
            "image": imgs[None],
            "intrinsics": K[None],
            "extrinsics": c2w[indices][None],
            "near": torch.full((1, len(indices)), 0.5),
            "far": torch.full((1, len(indices)), 200.0),
            "index": indices[None],
        }
        if not with_images:
            out.pop("image")
        return out

    return scene, make_views(c_idx, True), make_views(t_idx, True)


def transform_views(v: dict, scale: float):
    out = {k: (x.clone() if torch.is_tensor(x) else x) for k, x in v.items()}
    out["extrinsics"][..., :3, 3] *= scale
    out["near"] *= scale
    out["far"] *= scale
    return out


def image_metrics(gt: torch.Tensor, pred: torch.Tensor) -> dict[str, float]:
    gt_b = rearrange(gt, "b v c h w -> (b v) c h w")
    pr_b = rearrange(pred.clamp(0, 1), "b v c h w -> (b v) c h w")
    return {
        "psnr": float(compute_psnr(gt_b, pr_b).mean()),
        "ssim": float(compute_ssim(gt_b, pr_b).mean()),
        "l1": float((gt_b - pr_b).abs().mean()),
    }


def consistency_metrics(ref: torch.Tensor, got: torch.Tensor) -> dict[str, float]:
    d = got - ref
    rel = torch.sqrt(d.square().mean()) / torch.sqrt(ref.square().mean()).clamp_min(1e-12)
    mse = d.square().mean().clamp_min(1e-12)
    return {
        "rgb_rel_l2": float(rel),
        "rgb_l1": float(d.abs().mean()),
        "rgb_psnr_to_nominal": float(-10.0 * torch.log10(mse)),
        "rgb_max_abs": float(d.abs().max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="*", default=[0.8, 1.25, 0.3, 3.0])
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(args.device)
    scene, context, target = load_eval_scene(args.scene_index)
    encoder = make_encoder(dev)
    decoder = DecoderSplattingCUDA(
        DecoderSplattingCUDACfg(name="splatting_cuda"),
        SimpleNamespace(background_color=[0.0, 0.0, 0.0]),
    ).eval().to(dev)

    def encode(ctx):
        with torch.inference_mode():
            return encoder(todev(ctx, dev), global_step=0, deterministic=True, scene_names=[scene])

    def render(output, tgt):
        t = todev(tgt, dev)
        with torch.inference_mode():
            return decoder(
                output["gaussians"],
                t["extrinsics"],
                t["intrinsics"],
                t["near"],
                t["far"],
                (256, 448),
            ).color

    gt = target["image"].to(dev)
    nominal_out = encode(context)
    nominal_rgb = render(nominal_out, target)
    setup = {
        "event": "setup",
        "scene": scene,
        "context_indices": context["index"].tolist(),
        "target_indices": target["index"].tolist(),
        "nominal_quality": image_metrics(gt, nominal_rgb),
    }
    print(json.dumps(setup, sort_keys=True), flush=True)

    hooks = UnitAdapterHooks(encoder, q0=0.5, scale_stat="near").install()
    try:
        hooks.set_context(context)
        adapted_nominal = hooks.adapt_output(encode(context))
        adapted_nominal_rgb = render(adapted_nominal, target)
        print(json.dumps({
            "event": "identity_check",
            **consistency_metrics(nominal_rgb, adapted_nominal_rgb),
        }, sort_keys=True), flush=True)

        for scale in args.scales:
            c_scaled = transform(context, scale)
            t_scaled = transform_views(target, scale)

            # Temporarily remove hooks for vanilla prediction.
            hooks.close()
            vanilla_out = encode(c_scaled)
            vanilla_rgb = render(vanilla_out, t_scaled)

            hooks.install()
            hooks.set_context(c_scaled)
            adapted_out = hooks.adapt_output(encode(c_scaled))
            adapted_rgb = render(adapted_out, t_scaled)

            print(json.dumps({
                "event": "result",
                "scale": scale,
                "vanilla_consistency": consistency_metrics(nominal_rgb, vanilla_rgb),
                "adapted_consistency": consistency_metrics(nominal_rgb, adapted_rgb),
                "vanilla_quality": image_metrics(gt, vanilla_rgb),
                "adapted_quality": image_metrics(gt, adapted_rgb),
            }, sort_keys=True), flush=True)
    finally:
        hooks.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Paired standard native NVS quality sanity for UnitRepair3D.

Protocol: experiments/native_quality_21scene_prereg.json.

This is deliberately not a quality-improvement experiment.  It renders every
non-context view in the upstream 50-frame DL3DV evaluation list and reports the
released checkpoint's ordinary PSNR/SSIM.  The only acceptance statement is
checkpoint preservation: installing the unchanged declarative UnitRepair plan
at a=1 must keep model outputs, rendered pixels, and per-target quality metrics
exactly unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PREREG = ROOT / "experiments" / "native_quality_21scene_prereg.json"
LOCKED_PREREG_SHA = "ed1e428afae3b29cabf55497dbb903120f4b585d7370feda68aa53cb17cd8914"
OUT_DIR = ROOT / "results" / "native_quality_21scene"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_protocol(model_name: str) -> tuple[dict, dict]:
    if sha256(PREREG) != LOCKED_PREREG_SHA:
        raise RuntimeError("native-quality preregistration changed after lock")
    pre = json.loads(PREREG.read_text())
    model = pre["models"][model_name]
    checkpoint = ROOT / model["checkpoint"]
    spec = ROOT / model["contract_spec"]
    if checkpoint.stat().st_size != int(model["checkpoint_bytes"]):
        raise RuntimeError("checkpoint size changed")
    if sha256(checkpoint) != model["checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash changed")
    if sha256(spec) != model["contract_spec_sha256"]:
        raise RuntimeError("contract spec hash changed")
    manifest = ROOT / pre["scene_manifest"]
    eval_index = ROOT / pre["evaluation_index"]
    if sha256(manifest) != pre["scene_manifest_sha256"]:
        raise RuntimeError("scene manifest changed")
    if sha256(eval_index) != pre["evaluation_index_sha256"]:
        raise RuntimeError("evaluation index changed")
    metric_file = ROOT / "third_party" / model_name / "src" / "evaluation" / "metrics.py"
    if sha256(metric_file) != pre["metrics"]["implementation_sha256"]:
        raise RuntimeError(f"{model_name} metric implementation changed")
    return pre, model


def all_noncontext_indices(eval_index: Path, scene: str, context_indices: list[int]) -> list[int]:
    row = json.loads(eval_index.read_text())[scene]
    context = set(int(x) for x in context_indices)
    official = [int(x) for x in row["target"]]
    if len(official) != 50:
        raise RuntimeError(f"expected 50 upstream evaluation targets for {scene}")
    result = [x for x in official if x not in context]
    if len(result) != 48 or len(set(result)) != 48:
        raise RuntimeError(
            f"expected exactly 48 unique non-context targets for {scene}: "
            f"context={sorted(context)} count={len(result)}"
        )
    return result


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def tensor_identity(a: torch.Tensor, b: torch.Tensor) -> dict[str, object]:
    return {
        "torch_equal": bool(torch.equal(a, b)),
        "max_abs": max_abs(a, b),
        "shape": list(a.shape),
        "dtype": str(a.dtype),
    }


def gaussian_identity(raw, compiled) -> dict[str, dict[str, object]]:
    fields = {}
    for name in ("means", "covariances", "harmonics", "opacities", "scales", "rotations"):
        if hasattr(raw, name) and hasattr(compiled, name):
            a, b = getattr(raw, name), getattr(compiled, name)
            if torch.is_tensor(a) and torch.is_tensor(b):
                fields[name] = tensor_identity(a, b)
    if not fields:
        raise RuntimeError("no Gaussian fields available for native identity")
    return fields


def quality_metrics(gt: torch.Tensor, pred: torch.Tensor) -> tuple[dict[str, object], torch.Tensor, torch.Tensor]:
    # Both evaluated repositories ship byte-identical metric implementations.
    from src.evaluation.metrics import compute_psnr, compute_ssim

    gt_flat = rearrange(gt.clamp(0, 1), "b v c h w -> (b v) c h w")
    pred_flat = rearrange(pred.clamp(0, 1), "b v c h w -> (b v) c h w")
    psnr = compute_psnr(gt_flat, pred_flat)
    ssim = compute_ssim(gt_flat, pred_flat)
    return {
        "target_count": int(psnr.numel()),
        "psnr_mean": float(psnr.mean().item()),
        "psnr_median": float(psnr.median().item()),
        "ssim_mean": float(ssim.mean().item()),
        "ssim_median": float(ssim.median().item()),
        "psnr_per_target": [float(x) for x in psnr.cpu()],
        "ssim_per_target": [float(x) for x in ssim.cpu()],
    }, psnr, ssim


def run_depthsplat(args: argparse.Namespace, pre: dict, model_cfg: dict) -> Path:
    import experiments.depthsplat_dimensional_render_all as D
    import experiments.depthsplat_prevalence_unit_gcg as P
    import experiments.depthsplat_quality as Q
    import experiments.run_depthsplat_gcg as H
    from src.reconstruction_contracts import full_depthsplat_plan
    from src.unit_repair import install_repair

    manifest = json.loads((ROOT / pre["scene_manifest"]).read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk!r} outside frozen manifest")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scenes = P.scenes_for_chunk(args.chunk)
    examples = P.load_chunk_examples(args.chunk)
    if set(scenes) != set(examples):
        raise RuntimeError("DepthSplat chunk/index scene mismatch")
    model = H.make_encoder(device)
    state = D.GaugeState()
    rows = []

    def make_target(example: dict, scene: str, context_indices: list[int]) -> dict:
        indices = all_noncontext_indices(ROOT / pre["evaluation_index"], scene, context_indices)
        inds = torch.tensor(indices, dtype=torch.long)
        c2w, intrinsics = H.convert_poses(example["cameras"])
        images = torch.stack([P.decode(example["images"][int(i)]) for i in inds])
        images, intrinsics = H.rescale_and_crop(
            images, intrinsics[inds], tuple(model_cfg["image_shape"]), depths=None
        )
        return {
            "image": images[None],
            "intrinsics": intrinsics[None],
            "extrinsics": c2w[inds][None],
            "near": torch.full((1, len(inds)), float(model_cfg["near"])),
            "far": torch.full((1, len(inds)), float(model_cfg["far"])),
            "index": inds[None],
        }

    for scene in scenes:
        example = examples[scene]
        context_cpu = P.make_context(example, scene)
        context_indices = [int(x) for x in context_cpu["index"][0].tolist()]
        target_cpu = make_target(example, scene, context_indices)
        context = H.todev(context_cpu, device)
        target = H.todev(target_cpu, device)
        state.a = 1.0

        with torch.inference_mode():
            raw_pred = model(context, global_step=0, deterministic=True, scene_names=[scene])
            raw_render = Q.render_gaussians(raw_pred["gaussians"], target, args.render_chunk)

        installed = install_repair(model, full_depthsplat_plan(model), lambda: state.a)
        try:
            state.a = 1.0
            with torch.inference_mode():
                compiled_pred = model(context, global_step=0, deterministic=True, scene_names=[scene])
                compiled_render = Q.render_gaussians(
                    compiled_pred["gaussians"], target, args.render_chunk
                )
        finally:
            installed.close()

        raw_quality, raw_psnr, raw_ssim = quality_metrics(target["image"], raw_render)
        compiled_quality, compiled_psnr, compiled_ssim = quality_metrics(
            target["image"], compiled_render
        )
        model_identity = {
            "depth": tensor_identity(raw_pred["depths"], compiled_pred["depths"]),
            **{f"gaussians.{k}": v for k, v in gaussian_identity(raw_pred["gaussians"], compiled_pred["gaussians"]).items()},
        }
        render_identity = tensor_identity(raw_render, compiled_render)
        checks = {
            "model_native_exact": all(v["torch_equal"] and v["max_abs"] == 0.0 for v in model_identity.values()),
            "render_native_exact": render_identity["torch_equal"] and render_identity["max_abs"] == 0.0,
            "psnr_native_exact": bool(torch.equal(raw_psnr, compiled_psnr)),
            "ssim_native_exact": bool(torch.equal(raw_ssim, compiled_ssim)),
            "target_count_48": int(raw_psnr.numel()) == 48,
        }
        rows.append({
            "scene": scene,
            "chunk": args.chunk,
            "context_indices": context_indices,
            "target_indices": [int(x) for x in target_cpu["index"][0].tolist()],
            "model_identity": model_identity,
            "render_identity": render_identity,
            "raw_quality": raw_quality,
            "compiled_quality": compiled_quality,
            "checks": checks,
        })
        print(json.dumps({
            "event": "scene_done", "model": "depthsplat", "scene": scene,
            "psnr": raw_quality["psnr_mean"], "ssim": raw_quality["ssim_mean"],
            "render_exact": checks["render_native_exact"],
            "metrics_exact": checks["psnr_native_exact"] and checks["ssim_native_exact"],
        }, sort_keys=True), flush=True)
        del raw_pred, compiled_pred, raw_render, compiled_render, context, target
        torch.cuda.empty_cache()

    result = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": sha256(PREREG),
            "model": "DepthSplat released DL3DV checkpoint",
            "chunk": args.chunk,
            "checkpoint_sha256": model_cfg["checkpoint_sha256"],
            "contract_spec_sha256": model_cfg["contract_spec_sha256"],
            "metric_implementation_sha256": pre["metrics"]["implementation_sha256"],
            "target_policy": pre["target_policy"],
            "render_chunk": args.render_chunk,
        },
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"depthsplat_{args.chunk.removesuffix('.torch')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def run_mvsplat(args: argparse.Namespace, pre: dict, model_cfg: dict) -> Path:
    import experiments.mvsplat_21scene_unit_gcg as R
    import experiments.mvsplat_dimensional_render_all as MR
    import experiments.run_mvsplat_gcg as H
    from src.reconstruction_contracts import full_mvsplat_plan
    from src.unit_repair import install_repair

    manifest = json.loads((ROOT / pre["scene_manifest"]).read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk!r} outside frozen manifest")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scenes = R.scenes_for_chunk(args.chunk)
    examples = R.load_chunk_examples(args.chunk)
    if set(scenes) != set(examples):
        raise RuntimeError("MVSplat chunk/index scene mismatch")
    encoder = H.make_encoder(device, 2)
    state = MR.UnitState()
    rows = []

    def make_target(example: dict, scene: str, context_indices: list[int]) -> dict:
        indices = all_noncontext_indices(ROOT / pre["evaluation_index"], scene, context_indices)
        inds = torch.tensor(indices, dtype=torch.long)
        ext, intr, images = R.pose_and_images(example, inds)
        return {
            "image": images[None],
            "intrinsics": intr[None],
            "extrinsics": ext[None],
            "near": torch.full((1, len(inds)), float(model_cfg["near"])),
            "far": torch.full((1, len(inds)), float(model_cfg["far"])),
            "index": inds[None],
        }

    def infer(context_cpu: dict, scene: str):
        dump = {}
        with torch.inference_mode():
            g = encoder(
                R.to_device(context_cpu, device),
                global_step=300000,
                deterministic=True,
                visualization_dump=dump,
                scene_names=[scene],
            )
        return g, dump["depth"]

    for scene in scenes:
        example = examples[scene]
        context_cpu = R.make_context(example, scene)
        context_indices = [int(x) for x in context_cpu["index"][0].tolist()]
        target_cpu = make_target(example, scene, context_indices)
        target_gt = target_cpu["image"].to(device)
        state.a = 1.0

        raw_g, raw_depth = infer(context_cpu, scene)
        with torch.inference_mode():
            raw_render = MR.render_all(raw_g, target_cpu, device, args.render_chunk)

        installed = install_repair(encoder, full_mvsplat_plan(encoder), lambda: state.a)
        try:
            state.a = 1.0
            compiled_g, compiled_depth = infer(context_cpu, scene)
            with torch.inference_mode():
                compiled_render = MR.render_all(
                    compiled_g, target_cpu, device, args.render_chunk
                )
        finally:
            installed.close()

        raw_quality, raw_psnr, raw_ssim = quality_metrics(target_gt, raw_render)
        compiled_quality, compiled_psnr, compiled_ssim = quality_metrics(
            target_gt, compiled_render
        )
        model_identity = {
            "depth": tensor_identity(raw_depth, compiled_depth),
            **{f"gaussians.{k}": v for k, v in gaussian_identity(raw_g, compiled_g).items()},
        }
        render_identity = tensor_identity(raw_render, compiled_render)
        checks = {
            "model_native_exact": all(v["torch_equal"] and v["max_abs"] == 0.0 for v in model_identity.values()),
            "render_native_exact": render_identity["torch_equal"] and render_identity["max_abs"] == 0.0,
            "psnr_native_exact": bool(torch.equal(raw_psnr, compiled_psnr)),
            "ssim_native_exact": bool(torch.equal(raw_ssim, compiled_ssim)),
            "target_count_48": int(raw_psnr.numel()) == 48,
        }
        rows.append({
            "scene": scene,
            "chunk": args.chunk,
            "context_indices": context_indices,
            "target_indices": [int(x) for x in target_cpu["index"][0].tolist()],
            "model_identity": model_identity,
            "render_identity": render_identity,
            "raw_quality": raw_quality,
            "compiled_quality": compiled_quality,
            "checks": checks,
        })
        print(json.dumps({
            "event": "scene_done", "model": "mvsplat", "scene": scene,
            "psnr": raw_quality["psnr_mean"], "ssim": raw_quality["ssim_mean"],
            "render_exact": checks["render_native_exact"],
            "metrics_exact": checks["psnr_native_exact"] and checks["ssim_native_exact"],
        }, sort_keys=True), flush=True)
        del raw_g, compiled_g, raw_depth, compiled_depth, raw_render, compiled_render
        torch.cuda.empty_cache()

    result = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": sha256(PREREG),
            "model": "MVSplat released DL3DV checkpoint",
            "chunk": args.chunk,
            "checkpoint_sha256": model_cfg["checkpoint_sha256"],
            "contract_spec_sha256": model_cfg["contract_spec_sha256"],
            "metric_implementation_sha256": pre["metrics"]["implementation_sha256"],
            "target_policy": pre["target_policy"],
            "render_chunk": args.render_chunk,
        },
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"mvsplat_{args.chunk.removesuffix('.torch')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat"], required=True)
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--render-chunk", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    pre, model_cfg = load_protocol(args.model)
    path = (
        run_depthsplat(args, pre, model_cfg)
        if args.model == "depthsplat"
        else run_mvsplat(args, pre, model_cfg)
    )
    print(f"RESULT_JSON={path}", flush=True)


if __name__ == "__main__":
    main()

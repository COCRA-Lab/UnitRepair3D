#!/usr/bin/env python3
"""Natural MVSplat repository-default preprocessing/checkpoint compatibility test.

The pinned MVSplat dataset default enables ``make_baseline_1`` and scales
near/far with the same two-view baseline, while the released RE10K experiment
explicitly overrides both settings to false. This runner composes the released
RE10K checkpoint with (1) its official experiment convention, (2) the
repository dataset-default preprocessing, and (3) that same default
preprocessing plus the existing UnitRepair physical-interface compiler.

This is a configuration-compatibility experiment, not a claim that upstream
MVSplat contains a bug: the official experiment intentionally overrides the
dataset default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.mvsplat_re10k_unit_gcg as B
import experiments.mvsplat_dimensional_render_all as MR
import experiments.run_mvsplat_gcg as H
from src.reconstruction_contracts import full_mvsplat_plan
from src.unit_repair import install_repair

PROTOCOL = ROOT / "experiments" / "mvsplat_re10k_default_preprocessor_abi_protocol.json"
LOCKED_PROTOCOL_SHA = "f02bdeebc3ecbd59790a6bd15fda6fe1e49d7ef6f62fc0761d8c91a36d52ae9d"
CHECKPOINT = ROOT / "third_party" / "mvsplat" / "checkpoints" / "re10k-hf-mirror.ckpt"
OUT_DIR = ROOT / "results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((candidate.float() - reference.float()).reshape(-1))
    den = torch.linalg.vector_norm(reference.float().reshape(-1)).clamp_min(1e-12)
    return float((num / den).item())


def make_re10k_encoder(device: torch.device):
    encoder = H.make_encoder(device, 2)
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"]
    state = {k[len("encoder.") :]: v for k, v in raw.items() if k.startswith("encoder.")}
    loaded = encoder.load_state_dict(state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError((loaded.missing_keys, loaded.unexpected_keys))
    return encoder


def clone_batch(batch: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}


def apply_repository_default(context: dict, target: dict):
    """Replicate upstream dataset_re10k.py make_baseline_1 + scale-bounds logic."""
    ctx = clone_batch(context)
    tgt = clone_batch(target)
    a, b = ctx["extrinsics"][0, :, :3, 3]
    baseline = float(torch.linalg.vector_norm(a - b).item())
    if baseline <= 1e-3:
        raise RuntimeError(f"upstream baseline_epsilon would reject scene: {baseline}")
    for batch in (ctx, tgt):
        batch["extrinsics"][..., :3, 3] /= baseline
        batch["near"] /= baseline
        batch["far"] /= baseline
    return ctx, tgt, baseline


def geometry_to_official(gaussians, depth, baseline: float):
    return {
        "depth": depth * baseline,
        "means": gaussians.means * baseline,
        "covariances": gaussians.covariances * (baseline * baseline),
        "opacities": gaussians.opacities,
    }


def mapping_metrics(reference_g, reference_depth, reference_rgb, candidate_g, candidate_depth, candidate_rgb, baseline: float):
    c = geometry_to_official(candidate_g, candidate_depth, baseline)
    rgb_delta = candidate_rgb.clamp(0, 1) - reference_rgb.clamp(0, 1)
    return {
        "rgb_mae_to_official_native": float(rgb_delta.abs().mean().item()),
        "rgb_max_abs_to_official_native": float(rgb_delta.abs().max().item()),
        "depth_rel_l2_to_official_unit": rel_l2(c["depth"], reference_depth),
        "means_rel_l2_to_official_unit": rel_l2(c["means"], reference_g.means),
        "cov_rel_l2_to_official_unit": rel_l2(c["covariances"], reference_g.covariances),
        "opacity_rel_l2": rel_l2(c["opacities"], reference_g.opacities),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, choices=[0, 1], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--render-chunk", type=int, default=3)
    args = ap.parse_args()

    if sha256(PROTOCOL) != LOCKED_PROTOCOL_SHA:
        raise RuntimeError("natural preprocessing ABI protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    scene_spec = pre["scenes"][args.scene_index]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    B.IMAGE_SHAPE = tuple(pre["upstream_configuration_provenance"]["official_image_shape"])
    B.NEAR = float(pre["upstream_configuration_provenance"]["official_near"])
    B.FAR = float(pre["upstream_configuration_provenance"]["official_far"])
    scene, official_context, official_target = B.load_scene(args.scene_index)
    if scene != scene_spec["scene"]:
        raise RuntimeError((scene, scene_spec["scene"]))
    if official_context["index"].tolist()[0] != scene_spec["context"]:
        raise RuntimeError("context index mismatch")
    if official_target["index"].tolist()[0] != scene_spec["target"]:
        raise RuntimeError("target index mismatch")

    default_context, default_target, baseline = apply_repository_default(official_context, official_target)
    encoder = make_re10k_encoder(device)

    def infer(batch_cpu: dict):
        batch = B.to_device(batch_cpu, device)
        dump = {}
        with torch.inference_mode():
            gaussians = encoder(
                batch,
                global_step=300000,
                deterministic=True,
                visualization_dump=dump,
                scene_names=[scene],
            )
        return gaussians, dump["depth"]

    def render(gaussians, target_cpu: dict):
        with torch.inference_mode():
            return MR.render_all(gaussians, target_cpu, device, render_chunk=args.render_chunk)

    ref_g, ref_depth = infer(official_context)
    ref_rgb = render(ref_g, official_target)
    gt = official_target["image"].to(ref_rgb.device)
    official_quality = MR.quality_metrics(gt, ref_rgb)

    raw_g, raw_depth = infer(default_context)
    raw_rgb = render(raw_g, default_target)
    raw_mapping = mapping_metrics(ref_g, ref_depth, ref_rgb, raw_g, raw_depth, raw_rgb, baseline)
    raw_quality = MR.quality_metrics(gt, raw_rgb)

    ref_inv_span = 1.0 / B.NEAR - 1.0 / B.FAR
    current_inv_span = float((1.0 / default_context["near"] - 1.0 / default_context["far"]).mean())
    unit_ratio_a = current_inv_span / ref_inv_span
    installed = install_repair(encoder, full_mvsplat_plan(encoder), lambda: unit_ratio_a)
    try:
        compiled_g, compiled_depth = infer(default_context)
        compiled_rgb = render(compiled_g, default_target)
    finally:
        installed.close()
    compiled_mapping = mapping_metrics(ref_g, ref_depth, ref_rgb, compiled_g, compiled_depth, compiled_rgb, baseline)
    compiled_quality = MR.quality_metrics(gt, compiled_rgb)

    th = pre["inherited_thresholds"]
    checks = {
        "baseline_ratio_matches_unit_state": abs(unit_ratio_a - baseline) <= 1e-5 * max(1.0, abs(baseline)),
        "repo_default_materially_changes_native_mapping": raw_mapping["rgb_mae_to_official_native"] > float(th["material_mapping_change_rgb_mae_gt"]),
        "compiled_recovers_native_mapping": compiled_mapping["rgb_mae_to_official_native"] < float(th["compiled_mapping_recovery_rgb_mae_lt"]),
    }
    result = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_PROTOCOL_SHA,
            "scene_index": args.scene_index,
            "scene": scene,
            "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "checkpoint_sha256": sha256(CHECKPOINT),
            "upstream_default_config": pre["upstream_configuration_provenance"]["dataset_default"],
            "official_experiment_config": pre["upstream_configuration_provenance"]["official_released_experiment"],
            "claim_boundary": pre["claim_boundary"],
        },
        "preprocessing": {
            "context_baseline_official_units": baseline,
            "repository_default_world_scale": 1.0 / baseline,
            "compiled_unit_ratio_a": unit_ratio_a,
            "official_near_far": [B.NEAR, B.FAR],
            "repo_default_near_far": [float(default_context["near"].mean()), float(default_context["far"].mean())],
        },
        "mapping_to_official_native": {
            "repo_default_raw": raw_mapping,
            "repo_default_compiled": compiled_mapping,
        },
        "gt_quality": {
            "official_native": official_quality,
            "repo_default_raw": raw_quality,
            "repo_default_compiled": compiled_quality,
            "raw_minus_official_psnr": raw_quality["psnr_mean"] - official_quality["psnr_mean"],
            "compiled_minus_official_psnr": compiled_quality["psnr_mean"] - official_quality["psnr_mean"],
            "raw_minus_official_ssim": raw_quality["ssim_mean"] - official_quality["ssim_mean"],
            "compiled_minus_official_ssim": compiled_quality["ssim_mean"] - official_quality["ssim_mean"],
        },
        "checks": checks,
        "all_primary_checks_pass": all(checks.values()),
    }
    out = OUT_DIR / f"mvsplat_re10k_default_preprocessor_abi_scene{args.scene_index}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "result": str(out),
        "scene": scene,
        "baseline": baseline,
        "unit_ratio_a": unit_ratio_a,
        "raw_rgb_mae": raw_mapping["rgb_mae_to_official_native"],
        "compiled_rgb_mae": compiled_mapping["rgb_mae_to_official_native"],
        "quality": result["gt_quality"],
        "checks": checks,
    }, indent=2), flush=True)
    if not result["all_primary_checks_pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()

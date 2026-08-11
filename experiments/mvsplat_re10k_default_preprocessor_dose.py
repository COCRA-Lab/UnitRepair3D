#!/usr/bin/env python3
"""Frozen MVSplat repository-default preprocessing dose-response experiment.

Protocol: experiments/mvsplat_re10k_default_preprocessor_dose_protocol.json.
Pair selection uses camera geometry only and is frozen before model inference.
Each pair compares the released RE10K checkpoint under four conditions:
  1) official released experiment convention;
  2) repository dataset-default baseline normalization, raw;
  3) the same normalized API plus the existing UnitRepair compiler;
  4) a whole-model known-global-unit conjugation baseline.

The upstream repository intentionally disables baseline normalization in the
released RE10K experiment. This runner therefore studies a real configuration
composition surface, not an upstream-bug claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

PROTOCOL = ROOT / "experiments" / "mvsplat_re10k_default_preprocessor_dose_protocol.json"
LOCKED_SHA = "dbf722726514eaec8924bd028c6ba058c5e3f840581c6a59b865e7332bb00edc"
DATA = ROOT / "external_data" / "depthsplat" / "re10k_720p_test_subset" / "test"
CHECKPOINT = ROOT / "third_party" / "mvsplat" / "checkpoints" / "re10k-hf-mirror.ckpt"
OUT = ROOT / "results" / "mvsplat_re10k_default_preprocessor_dose"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clone_batch(batch: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}


def rescale_world(batch: dict, factor: float) -> dict:
    out = clone_batch(batch)
    out["extrinsics"][..., :3, 3] *= float(factor)
    out["near"] *= float(factor)
    out["far"] *= float(factor)
    return out


def make_encoder(device: torch.device):
    encoder = H.make_encoder(device, 2)
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"]
    state = {k[len("encoder.") :]: v for k, v in raw.items() if k.startswith("encoder.")}
    loaded = encoder.load_state_dict(state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError((loaded.missing_keys, loaded.unexpected_keys))
    return encoder


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    n = torch.linalg.vector_norm((candidate.float() - reference.float()).reshape(-1))
    d = torch.linalg.vector_norm(reference.float().reshape(-1)).clamp_min(1e-12)
    return float((n / d).item())


def to_official_geometry(gaussians, depth, baseline: float):
    return {
        "depth": depth * baseline,
        "means": gaussians.means * baseline,
        "covariances": gaussians.covariances * (baseline * baseline),
        "opacities": gaussians.opacities,
    }


def gaussians_in_external_unit(gaussians, baseline: float):
    """Convert an official-unit Gaussian output to baseline-normalized units."""
    return type(gaussians)(
        means=gaussians.means / baseline,
        covariances=gaussians.covariances / (baseline * baseline),
        harmonics=gaussians.harmonics,
        opacities=gaussians.opacities,
    )


def mapping_metrics(ref_g, ref_depth, ref_rgb, g, depth, rgb, baseline: float):
    cur = to_official_geometry(g, depth, baseline)
    drgb = rgb.clamp(0, 1) - ref_rgb.clamp(0, 1)
    vals = {
        "rgb_mae_to_official_native": float(drgb.abs().mean().item()),
        "rgb_max_abs_to_official_native": float(drgb.abs().max().item()),
        "depth_rel_l2_to_official_unit": rel_l2(cur["depth"], ref_depth),
        "means_rel_l2_to_official_unit": rel_l2(cur["means"], ref_g.means),
        "cov_rel_l2_to_official_unit": rel_l2(cur["covariances"], ref_g.covariances),
        "opacity_rel_l2": rel_l2(cur["opacities"], ref_g.opacities),
    }
    vals["geometry_max_rel_l2"] = max(
        vals["depth_rel_l2_to_official_unit"],
        vals["means_rel_l2_to_official_unit"],
        vals["cov_rel_l2_to_official_unit"],
    )
    return vals


def process_pair(pair_index: int, pair: dict, pre: dict, model, state: dict, device: torch.device, render_chunk: int):
    payload = torch.load(DATA / pair["chunk"], map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        payload = [payload]
    example = next((x for x in payload if x.get("key") == pair["scene"]), None)
    if example is None:
        raise KeyError((pair["scene"], pair["chunk"]))

    official_context = B.make_views(example, pair["context"])
    official_target = B.make_views(example, pair["target"])
    a, b = official_context["extrinsics"][0, :, :3, 3]
    baseline = float(torch.linalg.vector_norm(a - b).item())
    if abs(baseline - float(pair["geometry_only_baseline"])) > 2e-6:
        raise RuntimeError(f"baseline changed after freeze: {baseline} vs {pair['geometry_only_baseline']}")
    default_context = rescale_world(official_context, 1.0 / baseline)
    default_target = rescale_world(official_target, 1.0 / baseline)

    def infer(batch_cpu: dict):
        batch = B.to_device(batch_cpu, device)
        dump = {}
        with torch.inference_mode():
            g = model(
                batch,
                global_step=300000,
                deterministic=True,
                visualization_dump=dump,
                scene_names=[pair["scene"]],
            )
        return g, dump["depth"]

    def render(g, target_cpu: dict):
        with torch.inference_mode():
            return MR.render_all(g, target_cpu, device, render_chunk=render_chunk)

    # Released checkpoint convention; compiler wrapper is identity at a=1.
    state["a"] = 1.0
    ref_g, ref_depth = infer(official_context)
    ref_rgb = render(ref_g, official_target)
    gt = official_target["image"].to(ref_rgb.device)
    ref_quality = MR.quality_metrics(gt, ref_rgb)

    # Repository dataset default applied directly to the released checkpoint.
    state["a"] = 1.0
    raw_g, raw_depth = infer(default_context)
    raw_rgb = render(raw_g, default_target)
    raw_map = mapping_metrics(ref_g, ref_depth, ref_rgb, raw_g, raw_depth, raw_rgb, baseline)
    raw_quality = MR.quality_metrics(gt, raw_rgb)

    # Local UnitRepair physical-interface compiler.
    ref_span = 1.0 / float(pre["upstream_configuration_provenance"]["official_near"]) - 1.0 / float(pre["upstream_configuration_provenance"]["official_far"])
    cur_span = float((1.0 / default_context["near"] - 1.0 / default_context["far"]).mean())
    state["a"] = cur_span / ref_span
    compiled_g, compiled_depth = infer(default_context)
    compiled_rgb = render(compiled_g, default_target)
    compiled_map = mapping_metrics(ref_g, ref_depth, ref_rgb, compiled_g, compiled_depth, compiled_rgb, baseline)
    compiled_quality = MR.quality_metrics(gt, compiled_rgb)

    # Strong baseline: use known global scale to transport the complete outer API
    # to checkpoint units, run the raw checkpoint, then transport geometry back.
    state["a"] = 1.0
    outer_context = rescale_world(default_context, baseline)
    outer_g_official, outer_depth_official = infer(outer_context)
    outer_g = gaussians_in_external_unit(outer_g_official, baseline)
    outer_depth = outer_depth_official / baseline
    outer_rgb = render(outer_g, default_target)
    outer_map = mapping_metrics(ref_g, ref_depth, ref_rgb, outer_g, outer_depth, outer_rgb, baseline)
    outer_quality = MR.quality_metrics(gt, outer_rgb)

    th = pre["thresholds"]
    checks = {
        "unit_ratio_matches_baseline": abs(state.get("compiled_a", cur_span / ref_span) - baseline) <= 2e-5 * max(1.0, abs(baseline)),
        "compiled_rgb_recovers": compiled_map["rgb_mae_to_official_native"] < float(th["compiled_rgb_mae_lt"]),
        "compiled_geometry_recovers": compiled_map["geometry_max_rel_l2"] < float(th["compiled_geometry_max_rel_l2_lt"]),
        "compiled_quality_recovers": abs(compiled_quality["psnr_mean"] - ref_quality["psnr_mean"]) < float(th["compiled_abs_psnr_delta_db_lt"]) and abs(compiled_quality["ssim_mean"] - ref_quality["ssim_mean"]) < float(th["compiled_abs_ssim_delta_lt"]),
        "outer_adapter_rgb_recovers": outer_map["rgb_mae_to_official_native"] < float(th["outer_adapter_rgb_mae_lt"]),
    }
    row = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_SHA,
            "pair_index": pair_index,
            "scene": pair["scene"],
            "chunk": pair["chunk"],
            "context": pair["context"],
            "target": pair["target"],
            "separation": pair["separation"],
            "start_fraction": pair["start_fraction"],
        },
        "preprocessing": {
            "baseline_official_units": baseline,
            "abs_log_baseline": abs(math.log(baseline)),
            "repo_default_world_scale": 1.0 / baseline,
            "compiled_unit_ratio_a": cur_span / ref_span,
        },
        "mapping_to_official_native": {
            "repo_default_raw": raw_map,
            "repo_default_compiled": compiled_map,
            "outer_unit_adapter": outer_map,
        },
        "gt_quality": {
            "official_native": ref_quality,
            "repo_default_raw": raw_quality,
            "repo_default_compiled": compiled_quality,
            "outer_unit_adapter": outer_quality,
            "raw_psnr_delta_db": raw_quality["psnr_mean"] - ref_quality["psnr_mean"],
            "compiled_psnr_delta_db": compiled_quality["psnr_mean"] - ref_quality["psnr_mean"],
            "raw_ssim_delta": raw_quality["ssim_mean"] - ref_quality["ssim_mean"],
            "compiled_ssim_delta": compiled_quality["ssim_mean"] - ref_quality["ssim_mean"],
        },
        "raw_material_rgb": raw_map["rgb_mae_to_official_native"] > float(th["raw_rgb_material_mae_gt"]),
        "checks": checks,
        "all_recovery_checks_pass": all(checks.values()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"pair_{pair_index:02d}.json"
    out.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps({
        "pair": pair_index,
        "scene": pair["scene"],
        "baseline": baseline,
        "raw_rgb": raw_map["rgb_mae_to_official_native"],
        "raw_geom": raw_map["geometry_max_rel_l2"],
        "compiled_rgb": compiled_map["rgb_mae_to_official_native"],
        "compiled_geom": compiled_map["geometry_max_rel_l2"],
        "outer_rgb": outer_map["rgb_mae_to_official_native"],
        "raw_material": row["raw_material_rgb"],
        "checks": checks,
    }, sort_keys=True), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indices", type=int, nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--render-chunk", type=int, default=3)
    args = ap.parse_args()
    if sha256(PROTOCOL) != LOCKED_SHA:
        raise RuntimeError("dose protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    pairs = pre["pair_generation"]["pairs"]
    if any(i < 0 or i >= len(pairs) for i in args.indices):
        raise ValueError(args.indices)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    B.IMAGE_SHAPE = tuple(pre["upstream_configuration_provenance"]["official_image_shape"])
    B.NEAR = float(pre["upstream_configuration_provenance"]["official_near"])
    B.FAR = float(pre["upstream_configuration_provenance"]["official_far"])
    model = make_encoder(device)
    state = {"a": 1.0}
    installed = install_repair(model, full_mvsplat_plan(model), lambda: state["a"])
    try:
        for i in args.indices:
            process_pair(i, pairs[i], pre, model, state, device, args.render_chunk)
    finally:
        installed.close()


if __name__ == "__main__":
    main()

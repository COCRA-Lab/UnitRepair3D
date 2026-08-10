#!/usr/bin/env python3
"""Recover MVSplat's unknown learned-refiner exponent by executable hypotheses.

The two ports belonging to the learned disparity-refiner group are given, but
their common length exponent is withheld. We enumerate k in {-2,-1,0,1,2}.
Each candidate is audited on the real released checkpoint, compiled only for
raw failing groups, re-audited, checked for exact native identity, and tested
against the independently frozen final RGB/geometry laws from the original
21-scene MVSplat preregistration. Exactly one certified candidate may be chosen.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import audit_compile_trace as A  # noqa: E402
import mvsplat_dimensional_render_all as MR  # noqa: E402
import run_mvsplat_gcg as H  # noqa: E402
from src.contract_trace import ContractPortTracer, failing_repair_groups, fit_contract_ports  # noqa: E402
from src.reconstruction_contracts import mvsplat_contracts, plan_to_dict  # noqa: E402
from src.repair_validation import BoundaryLawCheck, certify_repair_candidate, select_unique_hypothesis  # noqa: E402
from src.unit_repair import install_repair, select_contracts_for_groups, synthesize_plan  # noqa: E402


def candidate_contracts(base_contracts, exponent: int):
    out = []
    for contract in base_contracts:
        cur = contract
        if cur.input_ports:
            ports = []
            for port in cur.input_ports:
                ports.append(replace(
                    port,
                    rules=tuple(replace(rule, exponent=exponent) for rule in port.rules),
                ))
            cur = replace(cur, input_ports=tuple(ports))
        if cur.output_rules:
            cur = replace(
                cur,
                output_rules=tuple(replace(rule, exponent=exponent) for rule in cur.output_rules),
            )
        out.append(cur)
    return tuple(out)


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((candidate.float() - reference.float()).reshape(-1))
    den = torch.linalg.vector_norm(reference.float().reshape(-1)).clamp_min(1e-12)
    return float((num / den).item())


def rgb_mae(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    return float((reference.clamp(0, 1) - candidate.clamp(0, 1)).abs().mean().item())


def native_diffs(ref_g, ref_depth, ref_rgb, g, depth, rgb):
    return {
        "depth_max_abs": float((depth - ref_depth).abs().max().item()),
        "means_max_abs": float((g.means - ref_g.means).abs().max().item()),
        "cov_max_abs": float((g.covariances - ref_g.covariances).abs().max().item()),
        "opacity_max_abs": float((g.opacities - ref_g.opacities).abs().max().item()),
        "rgb_max_abs": float((rgb - ref_rgb).abs().max().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--semantic-gap-threshold", type=float, default=0.05)
    ap.add_argument("--render-chunk", type=int, default=3)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scene, context = H.load_context(args.scene_index, args.views)
    target_scene, target = MR.load_target(args.scene_index, args.views)
    if target_scene != scene:
        raise RuntimeError("context/target scene mismatch")
    model = H.make_encoder(device, args.views)
    base_contracts, literals = mvsplat_contracts(model)
    prereg = json.loads((ROOT / "experiments" / "mvsplat_21scene_unit_gcg_prereg.json").read_text())
    thresholds = prereg["thresholds"]

    def infer(batch_cpu):
        dump = {}
        with torch.inference_mode():
            g = model(
                H.todev(batch_cpu, device),
                global_step=300000,
                deterministic=True,
                visualization_dump=dump,
                scene_names=[scene],
            )
        return g, dump["depth"]

    ref_g, ref_depth = infer(context)
    with torch.inference_mode():
        ref_rgb = MR.render_all(ref_g, target, device, render_chunk=args.render_chunk)

    candidates = {}
    certificates = {}
    for exponent in (-2, -1, 0, 1, 2):
        label = f"L^{exponent}"
        contracts = candidate_contracts(base_contracts, exponent)
        print(f"HYPOTHESIS {label}", flush=True)

        raw_tracer = ContractPortTracer(model, contracts).install()
        try:
            ref, obs, order, endpoints, raw_ratios = A.capture_suite(
                model, raw_tracer, H, A.load_backend("mvsplat")[2],
                context, scene, device, args.scales,
            )
            raw_rows = fit_contract_ports(endpoints, order, ref, obs)
            raw_summary = A.summarize(raw_rows, args.semantic_gap_threshold)
            groups = failing_repair_groups(raw_rows, semantic_gap_threshold=args.semantic_gap_threshold)
        finally:
            raw_tracer.close()

        selected = select_contracts_for_groups(groups, contracts)
        plan = synthesize_plan(
            selected,
            literals,
            source=f"MVSplat unknown-refiner-exponent hypothesis {label}",
        )
        state = {"a": 1.0}
        installed = install_repair(model, plan, lambda: state["a"])
        repaired_tracer = ContractPortTracer(model, contracts).install()
        try:
            ref2, obs2, order2, endpoints2, repaired_ratios = A.capture_suite(
                model, repaired_tracer, H, A.load_backend("mvsplat")[2],
                context, scene, device, args.scales, state=state,
            )
            repaired_rows = fit_contract_ports(endpoints2, order2, ref2, obs2)
            repaired_summary = A.summarize(repaired_rows, args.semantic_gap_threshold)

            state["a"] = 1.0
            native_g, native_depth = infer(context)
            with torch.inference_mode():
                native_rgb = MR.render_all(native_g, target, device, render_chunk=args.render_chunk)
            nd = native_diffs(ref_g, ref_depth, ref_rgb, native_g, native_depth, native_rgb)

            boundary_rows = {}
            for scale in args.scales:
                scaled_context = H.transform(context, scale)
                scaled_target = H.transform(target, scale)
                state["a"] = A.inverse_span(scaled_context) / A.inverse_span(context)
                g, depth = infer(scaled_context)
                with torch.inference_mode():
                    rgb = MR.render_all(g, scaled_target, device, render_chunk=args.render_chunk)
                boundary_rows[str(float(scale))] = {
                    "rgb_mae": rgb_mae(ref_rgb, rgb),
                    "depth_rel_l2_after_undo": rel_l2(depth / scale, ref_depth),
                    "means_rel_l2_after_undo": rel_l2(g.means / scale, ref_g.means),
                    "cov_rel_l2_after_undo": rel_l2(g.covariances / (scale * scale), ref_g.covariances),
                }
        finally:
            repaired_tracer.close()
            installed.close()

        max_rgb = max(x["rgb_mae"] for x in boundary_rows.values())
        max_depth = max(x["depth_rel_l2_after_undo"] for x in boundary_rows.values())
        max_means = max(x["means_rel_l2_after_undo"] for x in boundary_rows.values())
        max_cov = max(x["cov_rel_l2_after_undo"] for x in boundary_rows.values())
        native_exact = all(v == 0.0 for v in nd.values())
        typed_closure = repaired_summary["failed_typed_ports"] == 0
        cert = certify_repair_candidate(
            native_identity=native_exact,
            typed_closure=typed_closure,
            boundary_checks=(
                BoundaryLawCheck("rendered_RGB_L0", max_rgb < float(thresholds["repair_rgb_success_mae_lt"]), max_rgb, float(thresholds["repair_rgb_success_mae_lt"])),
                BoundaryLawCheck("depth_L1", max_depth < float(thresholds["repair_depth_rel_l2_lt"]), max_depth, float(thresholds["repair_depth_rel_l2_lt"])),
                BoundaryLawCheck("Gaussian_means_L1", max_means < float(thresholds["repair_means_rel_l2_lt"]), max_means, float(thresholds["repair_means_rel_l2_lt"])),
                BoundaryLawCheck("Gaussian_covariance_L2", max_cov < float(thresholds["repair_cov_rel_l2_lt"]), max_cov, float(thresholds["repair_cov_rel_l2_lt"])),
            ),
        )
        certificates[label] = cert
        candidates[label] = {
            "raw": raw_summary,
            "selected_repair_groups": list(groups),
            "plan": plan_to_dict(plan),
            "repaired": repaired_summary,
            "unit_ratios": {"raw": raw_ratios, "repaired": repaired_ratios},
            "native_identity_max_abs": nd,
            "boundary": boundary_rows,
            "certificate": cert.to_dict(),
        }
        print(json.dumps({
            "candidate": label,
            "accepted": cert.accepted,
            "selected_groups": list(groups),
            "typed_closure": typed_closure,
            "max_rgb_mae": max_rgb,
            "max_depth": max_depth,
            "reasons": list(cert.rejection_reasons),
        }, sort_keys=True), flush=True)

    selection = select_unique_hypothesis(certificates)
    expected = "L^-1"
    if not selection.unique or selection.selected_label != expected:
        raise AssertionError(f"failed to uniquely recover {expected}: {selection}")

    payload = {
        "metadata": {
            "model": "released MVSplat DL3DV checkpoint",
            "scene": scene,
            "scene_index": args.scene_index,
            "views": args.views,
            "unknown": "common physical exponent of learned full-resolution disparity-refiner input/output ports",
            "candidate_exponents": [-2, -1, 0, 1, 2],
            "known_literal_contracts_retained": [x.name for x in literals],
            "scales": args.scales,
            "selection_policy": "unique candidate passing empirical typed re-audit + exact native identity + frozen end-to-end RGB/geometry laws",
            "boundary_thresholds_reused_from": "experiments/mvsplat_21scene_unit_gcg_prereg.json",
        },
        "selection": selection.to_dict(),
        "expected_physical_type": expected,
        "recovered_expected_type": selection.selected_label == expected,
        "candidates": candidates,
    }
    out = ROOT / "results" / f"mvsplat_contract_hypothesis_search_scene{args.scene_index}_{args.views}v.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"result": str(out), "selection": selection.to_dict()}, indent=2), flush=True)


if __name__ == "__main__":
    main()

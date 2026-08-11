#!/usr/bin/env python3
"""Prospective trace-bracket CEGIS for physical repair closure synthesis.

This runner does not enumerate repair-group subsets and never reads
``repair_group`` labels or an expected closure.  Semantic contracts (locations
and L^k types) remain the trusted input to this experiment.  Starting from no
learned repair contracts, each iteration:

1. installs only the contracts synthesized so far plus established literals;
2. re-audits the *full* semantic contract set under the frozen unit orbit;
3. evaluates native identity and independent RGB/depth/means/covariance laws;
4. if the certificate fails, brackets the first typed output counterexample
   with the nearest preceding reliable dimensionful typed input using
   ``src.trace_bracket``; and
5. atomically adds every contract attached to that bracket.

The process succeeds only when the full independent certificate closes. Missing,
ambiguous, or non-progressing trace structure fails closed.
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
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from src.trace_bracket import extend_contract_set, propose_trace_bracket

PROTOCOL = ROOT / "experiments" / "trace_bracket_cegis_protocol.json"
LOCKED_SHA = "d160677116a7838ff76b83107ac22d7cd845c880cba9ca734883f189443051be"
OUT = ROOT / "results" / "trace_bracket_cegis"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_l2(a, b) -> float:
    n = torch.linalg.vector_norm((a.float() - b.float()).reshape(-1))
    d = torch.linalg.vector_norm(b.float().reshape(-1)).clamp_min(1e-12)
    return float((n / d).item())


def max_abs(a, b) -> float:
    return float((a.float() - b.float()).abs().max().item())


def rgb_mae(a, b) -> float:
    return float((a.clamp(0, 1) - b.clamp(0, 1)).abs().mean().item())


def native_zero(row: dict) -> bool:
    return all(float(v) == 0.0 for v in row.values())


def run_depthsplat(pre: dict, scene_row: dict, device: torch.device, output: Path) -> dict:
    import audit_compile_trace as A
    import depthsplat_prevalence_unit_gcg as P
    import depthsplat_prevalence_rgb_gcg as RGB
    import depthsplat_quality as Q
    import run_depthsplat_gcg as H
    from src.contract_trace import ContractPortTracer, fit_contract_ports
    from src.reconstruction_contracts import depthsplat_contracts, plan_to_dict
    from src.repair_validation import BoundaryLawCheck, certify_repair_candidate
    from src.unit_repair import install_repair, synthesize_plan

    scene = scene_row["scene"]
    chunk = scene_row["chunk"]
    scales = [float(x) for x in pre["unit_scales"]]
    ex = P.load_chunk_examples(chunk)
    context = P.make_context(ex[scene], scene)
    ci = [int(x) for x in context["index"][0].tolist()]
    if ci != scene_row["official_context_indices"]:
        raise RuntimeError(f"context mismatch {ci} != {scene_row['official_context_indices']}")
    target = RGB.make_target(ex[scene], scene, ci)
    target_dev = H.todev(target, device)
    model = H.make_encoder(device)
    contracts, literals = depthsplat_contracts(model)
    by_name = {c.name: c for c in contracts}
    if len(by_name) != len(contracts):
        raise RuntimeError("semantic contract names are not unique")

    def infer(c):
        with torch.inference_mode():
            return model(H.todev(c, device), global_step=0, deterministic=True, scene_names=[scene])

    ref = infer(context)
    with torch.inference_mode():
        ref_rgb = Q.render_gaussians(ref["gaussians"], target_dev, render_chunk=3)
    backend = A.load_backend("depthsplat")[2]
    thresholds = pre["thresholds"]["depthsplat"]
    refspan = A.inverse_span(context)

    def evaluate(selected_names: tuple[str, ...], iteration: int) -> dict:
        selected = tuple(by_name[name] for name in selected_names)
        plan = synthesize_plan(selected, literals, source=f"trace-bracket CEGIS DepthSplat iteration {iteration}")
        state = {"a": 1.0}
        installed = install_repair(model, plan, lambda: state["a"])
        tracer = ContractPortTracer(model, contracts).install()
        try:
            tref, obs, order, endpoints, _ = A.capture_suite(
                model, tracer, H, backend, context, scene, device, scales, state=state
            )
            rows = fit_contract_ports(endpoints, order, tref, obs)
            reaudit = A.summarize(rows, float(pre["typed_semantic_gap_threshold"]))
            state["a"] = 1.0
            native = infer(context)
            with torch.inference_mode():
                native_rgb = Q.render_gaussians(native["gaussians"], target_dev, render_chunk=3)
            native_id = {
                "depth_max_abs": max_abs(native["depths"], ref["depths"]),
                "means_max_abs": max_abs(native["gaussians"].means, ref["gaussians"].means),
                "covariances_max_abs": max_abs(native["gaussians"].covariances, ref["gaussians"].covariances),
                "opacities_max_abs": max_abs(native["gaussians"].opacities, ref["gaussians"].opacities),
                "rgb_max_abs": max_abs(native_rgb, ref_rgb),
            }
            boundary = {}
            for scale in scales:
                sc, st = H.transform(context, scale), H.transform(target, scale)
                state["a"] = A.inverse_span(sc) / refspan
                pred = infer(sc)
                with torch.inference_mode():
                    image = Q.render_gaussians(pred["gaussians"], H.todev(st, device), render_chunk=3)
                boundary[str(scale)] = {
                    "rgb_mae": rgb_mae(image, ref_rgb),
                    "depth_rel_l2_after_undo": rel_l2(pred["depths"] / scale, ref["depths"]),
                    "means_rel_l2_after_undo": rel_l2(pred["gaussians"].means / scale, ref["gaussians"].means),
                    "cov_rel_l2_after_undo": rel_l2(pred["gaussians"].covariances / (scale * scale), ref["gaussians"].covariances),
                }
        finally:
            tracer.close()
            installed.close()

        maxima = {
            key: max(row[key] for row in boundary.values())
            for key in ("rgb_mae", "depth_rel_l2_after_undo", "means_rel_l2_after_undo", "cov_rel_l2_after_undo")
        }
        cert = certify_repair_candidate(
            native_identity=native_zero(native_id),
            typed_closure=reaudit["failed_typed_ports"] == 0,
            boundary_checks=(
                BoundaryLawCheck("rendered_RGB_L0", maxima["rgb_mae"] < thresholds["rendered_rgb_mae_lt"], maxima["rgb_mae"], thresholds["rendered_rgb_mae_lt"]),
                BoundaryLawCheck("depth_L1", maxima["depth_rel_l2_after_undo"] < thresholds["depth_rel_l2_after_undo_lt"], maxima["depth_rel_l2_after_undo"], thresholds["depth_rel_l2_after_undo_lt"]),
                BoundaryLawCheck("Gaussian_means_L1", maxima["means_rel_l2_after_undo"] < thresholds["means_rel_l2_after_undo_lt"], maxima["means_rel_l2_after_undo"], thresholds["means_rel_l2_after_undo_lt"]),
                BoundaryLawCheck("Gaussian_covariance_L2", maxima["cov_rel_l2_after_undo"] < thresholds["covariance_rel_l2_after_undo_lt"], maxima["cov_rel_l2_after_undo"], thresholds["covariance_rel_l2_after_undo_lt"]),
            ),
        )
        return {
            "iteration": iteration,
            "installed_contract_names": list(selected_names),
            "plan": plan_to_dict(plan),
            "full_contract_reaudit": reaudit,
            "native_identity": native_id,
            "boundary": boundary,
            "maxima": maxima,
            "certificate": cert.to_dict(),
        }

    return run_loop(pre, scene_row, contracts, evaluate, output, "depthsplat")


def run_mvsplat(pre: dict, scene_row: dict, device: torch.device, output: Path) -> dict:
    import audit_compile_trace as A
    import mvsplat_21scene_unit_gcg as R
    import mvsplat_dimensional_render_all as MR
    import run_mvsplat_gcg as H
    from src.contract_trace import ContractPortTracer, fit_contract_ports
    from src.reconstruction_contracts import mvsplat_contracts, plan_to_dict
    from src.repair_validation import BoundaryLawCheck, certify_repair_candidate
    from src.unit_repair import install_repair, synthesize_plan

    scene = scene_row["scene"]
    chunk = scene_row["chunk"]
    scales = [float(x) for x in pre["unit_scales"]]
    ex = R.load_chunk_examples(chunk)
    context = R.make_context(ex[scene], scene)
    ci = [int(x) for x in context["index"][0].tolist()]
    if ci != scene_row["official_context_indices"]:
        raise RuntimeError(f"context mismatch {ci} != {scene_row['official_context_indices']}")
    target = R.make_target(ex[scene], scene, ci)
    model = H.make_encoder(device, 2)
    contracts, literals = mvsplat_contracts(model)
    by_name = {c.name: c for c in contracts}
    if len(by_name) != len(contracts):
        raise RuntimeError("semantic contract names are not unique")

    def infer(c):
        dump = {}
        with torch.inference_mode():
            g = model(R.to_device(c, device), global_step=300000, deterministic=True, visualization_dump=dump, scene_names=[scene])
        return g, dump["depth"]

    ref_g, ref_d = infer(context)
    with torch.inference_mode():
        ref_rgb = MR.render_all(ref_g, target, device, render_chunk=3)
    backend = A.load_backend("mvsplat")[2]
    thresholds = pre["thresholds"]["mvsplat"]
    refspan = A.inverse_span(context)

    def evaluate(selected_names: tuple[str, ...], iteration: int) -> dict:
        selected = tuple(by_name[name] for name in selected_names)
        plan = synthesize_plan(selected, literals, source=f"trace-bracket CEGIS MVSplat iteration {iteration}")
        state = {"a": 1.0}
        installed = install_repair(model, plan, lambda: state["a"])
        tracer = ContractPortTracer(model, contracts).install()
        try:
            tref, obs, order, endpoints, _ = A.capture_suite(
                model, tracer, H, backend, context, scene, device, scales, state=state
            )
            rows = fit_contract_ports(endpoints, order, tref, obs)
            reaudit = A.summarize(rows, float(pre["typed_semantic_gap_threshold"]))
            state["a"] = 1.0
            ng, nd = infer(context)
            with torch.inference_mode():
                nrgb = MR.render_all(ng, target, device, render_chunk=3)
            native = {
                "depth_max_abs": max_abs(nd, ref_d),
                "means_max_abs": max_abs(ng.means, ref_g.means),
                "covariances_max_abs": max_abs(ng.covariances, ref_g.covariances),
                "opacities_max_abs": max_abs(ng.opacities, ref_g.opacities),
                "rgb_max_abs": max_abs(nrgb, ref_rgb),
            }
            boundary = {}
            for scale in scales:
                sc, st = R.transform(context, scale), R.transform(target, scale)
                state["a"] = A.inverse_span(sc) / refspan
                g, d = infer(sc)
                with torch.inference_mode():
                    image = MR.render_all(g, st, device, render_chunk=3)
                boundary[str(scale)] = {
                    "rgb_mae": rgb_mae(image, ref_rgb),
                    "depth_rel_l2_after_undo": rel_l2(d / scale, ref_d),
                    "means_rel_l2_after_undo": rel_l2(g.means / scale, ref_g.means),
                    "cov_rel_l2_after_undo": rel_l2(g.covariances / (scale * scale), ref_g.covariances),
                }
        finally:
            tracer.close()
            installed.close()

        maxima = {
            key: max(row[key] for row in boundary.values())
            for key in ("rgb_mae", "depth_rel_l2_after_undo", "means_rel_l2_after_undo", "cov_rel_l2_after_undo")
        }
        cert = certify_repair_candidate(
            native_identity=native_zero(native),
            typed_closure=reaudit["failed_typed_ports"] == 0,
            boundary_checks=(
                BoundaryLawCheck("rendered_RGB_L0", maxima["rgb_mae"] < thresholds["rendered_rgb_mae_lt"], maxima["rgb_mae"], thresholds["rendered_rgb_mae_lt"]),
                BoundaryLawCheck("depth_L1", maxima["depth_rel_l2_after_undo"] < thresholds["depth_rel_l2_after_undo_lt"], maxima["depth_rel_l2_after_undo"], thresholds["depth_rel_l2_after_undo_lt"]),
                BoundaryLawCheck("Gaussian_means_L1", maxima["means_rel_l2_after_undo"] < thresholds["means_rel_l2_after_undo_lt"], maxima["means_rel_l2_after_undo"], thresholds["means_rel_l2_after_undo_lt"]),
                BoundaryLawCheck("Gaussian_covariance_L2", maxima["cov_rel_l2_after_undo"] < thresholds["covariance_rel_l2_after_undo_lt"], maxima["cov_rel_l2_after_undo"], thresholds["covariance_rel_l2_after_undo_lt"]),
            ),
        )
        return {
            "iteration": iteration,
            "installed_contract_names": list(selected_names),
            "plan": plan_to_dict(plan),
            "full_contract_reaudit": reaudit,
            "native_identity": native,
            "boundary": boundary,
            "maxima": maxima,
            "certificate": cert.to_dict(),
        }

    return run_loop(pre, scene_row, contracts, evaluate, output, "mvsplat")


def run_loop(pre: dict, scene_row: dict, contracts, evaluate, output: Path, model_name: str) -> dict:
    allowed = frozenset(c.name for c in contracts)
    current: tuple[str, ...] = ()
    trajectory = []
    seen = set()
    for iteration in range(int(pre["max_iterations"]) + 1):
        if current in seen:
            raise RuntimeError("CEGIS contract-set cycle")
        seen.add(current)
        state = evaluate(current, iteration)
        if state["certificate"]["accepted"]:
            trajectory.append(state)
            payload = {
                "metadata": {
                    "protocol": str(PROTOCOL.relative_to(ROOT)),
                    "protocol_sha256": LOCKED_SHA,
                    "algorithm": pre["algorithm"],
                    "model": model_name,
                    "scene": scene_row["scene"],
                    "chunk": scene_row["chunk"],
                    "official_context_indices": scene_row["official_context_indices"],
                    "reads_repair_group_fields": False,
                    "reads_expected_closure": False,
                    "enumerates_all_subsets": False,
                    "claim_boundary": pre["claim_boundary"],
                },
                "closed": True,
                "iterations": iteration,
                "final_contract_names": list(current),
                "trajectory": trajectory,
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2) + "\n")
            print(json.dumps({"result": str(output), "closed": True, "iterations": iteration, "final_contract_names": list(current)}, indent=2), flush=True)
            return payload

        proposal = propose_trace_bracket(state["full_contract_reaudit"]["rows"])
        proposed = tuple(extend_contract_set(current, proposal))
        unknown = set(proposed) - allowed
        if unknown:
            raise RuntimeError(f"trace bracket proposed unknown semantic contracts: {sorted(unknown)}")
        state["proposal"] = proposal.to_dict()
        state["next_contract_names"] = list(proposed)
        trajectory.append(state)
        current = proposed

    raise RuntimeError("trace-bracket CEGIS exceeded frozen iteration budget without closure")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat"], required=True)
    ap.add_argument("--scene-index", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if sha256(PROTOCOL) != LOCKED_SHA:
        raise RuntimeError("trace-bracket CEGIS protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    scenes = pre["scenes"][args.model]
    if not (0 <= args.scene_index < len(scenes)):
        raise IndexError(args.scene_index)
    if sha256(ROOT / pre["algorithm"]["path"]) != pre["algorithm"]["sha256"]:
        raise RuntimeError("trace-bracket algorithm changed after protocol freeze")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    scene_row = scenes[args.scene_index]
    output = OUT / f"{args.model}_scene{args.scene_index}.json"
    if args.model == "depthsplat":
        run_depthsplat(pre, scene_row, device, output)
    else:
        run_mvsplat(pre, scene_row, device, output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Held-out DepthSplat gaussian_regressor sibling-channel location search.

Protocol: experiments/depthsplat_port_location_heldout_prereg.json.
Every candidate uses the same correct L^1 semantic exponent. Only the input
slice attached to the gaussian_regressor metric-length contract changes among a
source-derived sibling set. The already established inverse-depth refiner,
Gaussian-size, and projective-literal contracts remain fixed and correct.

Acceptance is exactly the preregistered one: exact native identity,
candidate-typed re-audit closure, and rendered-RGB Unit-GCG MAE < 0.002 at all
four locked unit actions. Geometry is reported descriptively only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import audit_compile_trace as A  # noqa: E402
import depthsplat_prevalence_rgb_gcg as RGB  # noqa: E402
import depthsplat_prevalence_unit_gcg as P  # noqa: E402
import depthsplat_quality as Q  # noqa: E402
import run_depthsplat_gcg as H  # noqa: E402
from src.contract_trace import ContractPortTracer, fit_contract_ports  # noqa: E402
from src.reconstruction_contracts import depthsplat_contracts, plan_to_dict  # noqa: E402
from src.repair_validation import BoundaryLawCheck, certify_repair_candidate, select_unique_hypothesis  # noqa: E402
from src.unit_repair import install_repair, synthesize_plan  # noqa: E402

PREREG = ROOT / "experiments" / "depthsplat_port_location_heldout_prereg.json"
LOCKED_PREREG_SHA = "f96deaa176b6729983a90e04eec063369534996136b41dbafbd89fe0eb09ff78"
OUT = ROOT / "results" / "depthsplat_port_location_heldout.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    n = torch.linalg.vector_norm((candidate.float() - reference.float()).reshape(-1))
    d = torch.linalg.vector_norm(reference.float().reshape(-1)).clamp_min(1e-12)
    return float((n / d).item())


def max_abs(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float((candidate.float() - reference.float()).abs().max().item())


def rgb_mae(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float((candidate.clamp(0, 1) - reference.clamp(0, 1)).abs().mean().item())


def candidate_contracts(base_contracts, start: int, stop: int):
    out = []
    found = False
    for contract in base_contracts:
        if contract.repair_group != "depthsplat_gaussian_regressor":
            out.append(contract)
            continue
        if found:
            raise RuntimeError("duplicate DepthSplat gaussian-regressor repair group")
        found = True
        if len(contract.input_ports) != 1 or len(contract.input_ports[0].rules) != 1:
            raise RuntimeError("unexpected DepthSplat gaussian_regressor contract shape")
        port = contract.input_ports[0]
        rule = port.rules[0]
        if rule.exponent != 1:
            raise RuntimeError(f"expected fixed L^1 metric-depth exponent, got {rule.exponent}")
        moved = replace(
            contract,
            name=f"DepthSplat L1 gaussian_regressor candidate [{start}:{stop}]",
            input_ports=(replace(port, rules=(replace(rule, start=start, stop=stop, label=f"L1 candidate [{start}:{stop}]"),)),),
        )
        out.append(moved)
    if not found:
        raise RuntimeError("DepthSplat gaussian-regressor contract not found")
    return tuple(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if sha256(PREREG) != LOCKED_PREREG_SHA:
        raise RuntimeError("held-out DepthSplat port-location preregistration changed after lock")
    pre = json.loads(PREREG.read_text())
    checkpoint = ROOT / pre["model"]["checkpoint"]
    source = ROOT / pre["model"]["source_file"]
    spec = ROOT / pre["model"]["declarative_spec"]
    if checkpoint.stat().st_size != int(pre["model"]["checkpoint_bytes"]) or sha256(checkpoint) != pre["model"]["checkpoint_sha256"]:
        raise RuntimeError("checkpoint identity changed")
    if sha256(source) != pre["model"]["source_sha256"] or sha256(spec) != pre["model"]["declarative_spec_sha256"]:
        raise RuntimeError("source/spec identity changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    chunk = str(pre["heldout_scene"]["chunk"])
    scene = str(pre["heldout_scene"]["scene"])
    examples = P.load_chunk_examples(chunk)
    if scene not in examples:
        raise RuntimeError(f"held-out scene {scene} not in {chunk}")
    context = P.make_context(examples[scene], scene)
    context_indices = [int(x) for x in context["index"][0].tolist()]
    target = RGB.make_target(examples[scene], scene, context_indices)

    model = H.make_encoder(device)
    base_contracts, literals = depthsplat_contracts(model)
    reg = next(c for c in base_contracts if c.repair_group == "depthsplat_gaussian_regressor")
    correct_rule = reg.input_ports[0].rules[0]
    if (correct_rule.start, correct_rule.stop, correct_rule.exponent) != (3, 4, 1):
        raise RuntimeError(f"live declarative contract moved unexpectedly: {correct_rule}")

    def infer(batch_cpu):
        with torch.inference_mode():
            return model(
                H.todev(batch_cpu, device),
                global_step=0,
                deterministic=True,
                scene_names=[scene],
            )

    ref = infer(context)
    target_dev = H.todev(target, device)
    with torch.inference_mode():
        ref_rgb = Q.render_gaussians(ref["gaussians"], target_dev, render_chunk=3)

    infer_backend = A.load_backend("depthsplat")[2]
    scales = [float(x) for x in pre["unit_scales"]]
    rgb_threshold = float(pre["boundary_thresholds"]["rendered_rgb_mae_lt"])
    candidates = {}
    certificates = {}

    for cand in pre["candidate_generation"]["candidates"]:
        label = str(cand["label"])
        start, stop = map(int, cand["input_slice"])
        contracts = candidate_contracts(base_contracts, start, stop)
        plan = synthesize_plan(
            contracts,
            literals,
            source=f"DepthSplat held-out sibling-channel candidate {label}; fixed L^1",
        )
        state = {"a": 1.0}
        installed = install_repair(model, plan, lambda: state["a"])
        tracer = ContractPortTracer(model, contracts).install()
        try:
            trace_ref, obs, order, endpoints, ratios = A.capture_suite(
                model,
                tracer,
                H,
                infer_backend,
                context,
                scene,
                device,
                scales,
                state=state,
            )
            repaired_rows = fit_contract_ports(endpoints, order, trace_ref, obs)
            repaired_summary = A.summarize(repaired_rows, 0.05)

            state["a"] = 1.0
            native = infer(context)
            with torch.inference_mode():
                native_rgb = Q.render_gaussians(native["gaussians"], target_dev, render_chunk=3)
            native_identity = {
                "depth_max_abs": max_abs(native["depths"], ref["depths"]),
                "means_max_abs": max_abs(native["gaussians"].means, ref["gaussians"].means),
                "covariances_max_abs": max_abs(native["gaussians"].covariances, ref["gaussians"].covariances),
                "opacities_max_abs": max_abs(native["gaussians"].opacities, ref["gaussians"].opacities),
                "rgb_max_abs": max_abs(native_rgb, ref_rgb),
            }

            boundary = {}
            ref_span = A.inverse_span(context)
            for scale in scales:
                scaled_context = H.transform(context, scale)
                scaled_target = H.transform(target, scale)
                state["a"] = A.inverse_span(scaled_context) / ref_span
                pred = infer(scaled_context)
                with torch.inference_mode():
                    rendered = Q.render_gaussians(
                        pred["gaussians"], H.todev(scaled_target, device), render_chunk=3
                    )
                boundary[str(scale)] = {
                    "rgb_mae": rgb_mae(rendered, ref_rgb),
                    "depth_rel_l2_after_undo": rel_l2(pred["depths"] / scale, ref["depths"]),
                    "means_rel_l2_after_undo": rel_l2(pred["gaussians"].means / scale, ref["gaussians"].means),
                    "cov_rel_l2_after_undo": rel_l2(pred["gaussians"].covariances / (scale * scale), ref["gaussians"].covariances),
                }
        finally:
            tracer.close()
            installed.close()

        typed_closure = repaired_summary["failed_typed_ports"] == 0
        native_exact = all(v == 0.0 for v in native_identity.values())
        max_rgb = max(x["rgb_mae"] for x in boundary.values())
        max_depth = max(x["depth_rel_l2_after_undo"] for x in boundary.values())
        max_means = max(x["means_rel_l2_after_undo"] for x in boundary.values())
        max_cov = max(x["cov_rel_l2_after_undo"] for x in boundary.values())
        cert = certify_repair_candidate(
            native_identity=native_exact,
            typed_closure=typed_closure,
            boundary_checks=(
                BoundaryLawCheck("rendered_RGB_L0", max_rgb < rgb_threshold, max_rgb, rgb_threshold),
            ),
        )
        certificates[label] = cert
        candidates[label] = {
            "input_slice": [start, stop],
            "fixed_semantic_exponent": 1,
            "source_semantics": cand["source_semantics"],
            "expected_correct": bool(cand["expected_correct"]),
            "plan": plan_to_dict(plan),
            "typed_reaudit": repaired_summary,
            "unit_ratios": ratios,
            "native_identity": native_identity,
            "boundary": boundary,
            "descriptive_geometry_maxima": {
                "depth_rel_l2_after_undo": max_depth,
                "means_rel_l2_after_undo": max_means,
                "cov_rel_l2_after_undo": max_cov,
            },
            "certificate": cert.to_dict(),
        }
        print(json.dumps({
            "candidate": label,
            "slice": [start, stop],
            "typed_closure": typed_closure,
            "native_exact": native_exact,
            "accepted": cert.accepted,
            "max_rgb": max_rgb,
            "descriptive_max_depth": max_depth,
            "descriptive_max_means": max_means,
            "descriptive_max_cov": max_cov,
            "reasons": list(cert.rejection_reasons),
        }, sort_keys=True), flush=True)

    selection = select_unique_hypothesis(certificates)
    expected = str(pre["acceptance"]["expected_unique_candidate"])
    payload = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": sha256(PREREG),
            "model": "released DepthSplat DL3DV checkpoint",
            "checkpoint_sha256": sha256(checkpoint),
            "source_sha256": sha256(source),
            "spec_sha256": sha256(spec),
            "chunk": chunk,
            "scene": scene,
            "context_indices": context_indices,
            "target_indices": [int(x) for x in target["index"][0].tolist()],
            "views": int(pre["heldout_scene"]["views"]),
            "scales": scales,
            "candidate_generation": pre["candidate_generation"],
            "acceptance_boundary": {
                "rendered_rgb_mae_lt": rgb_threshold,
                "geometry_used_for_acceptance": False,
            },
            "claim_boundary": pre["claim_boundary"],
        },
        "selection": selection.to_dict(),
        "expected_unique_candidate": expected,
        "recovered_expected_port": selection.unique and selection.selected_label == expected,
        "candidates": candidates,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "result": str(OUT),
        "selection": selection.to_dict(),
        "recovered_expected_port": payload["recovered_expected_port"],
    }, indent=2), flush=True)
    if not payload["recovered_expected_port"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

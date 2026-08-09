#!/usr/bin/env python3
"""Audit -> select -> compile -> re-audit on a released 3D reconstruction model.

The only model-specific input is a sparse set of physical interface contracts.
No hidden activation names or hand-written repair equations are used for
selection.  One raw passive-unit scale orbit is traced at semantically typed
ports, every repair_group touched by a violated typed port is selected, declared
dimensionful literals are included, and UnitRepair compiles the resulting
native-identity wrappers.  The identical typed audit is then rerun.

Selection is intentionally non-greedy: all groups implicated by the *raw*
frontier are collected before any intervention, avoiding causal masking where
repairing an upstream producer makes a downstream input look well typed while
an unrestricted learned block remains unit-sensitive.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))


def load_backend(model_name: str):
    if model_name == "depthsplat":
        import run_depthsplat_gcg as H
        from src.reconstruction_contracts import depthsplat_contracts

        def make(device, views):
            if views not in (2, 4, 6):
                raise ValueError("DepthSplat runner supports 2/4/6 views")
            return H.make_encoder(device)

        def infer(model, context, scene, device):
            with torch.inference_mode():
                model(H.todev(context, device), global_step=0, deterministic=True, scene_names=[scene])

        return H, make, infer, depthsplat_contracts

    if model_name == "mvsplat":
        import run_mvsplat_gcg as H
        from src.reconstruction_contracts import mvsplat_contracts

        def make(device, views):
            return H.make_encoder(device, views)

        def infer(model, context, scene, device):
            dump = {}
            with torch.inference_mode():
                model(
                    H.todev(context, device),
                    global_step=300000,
                    deterministic=True,
                    visualization_dump=dump,
                    scene_names=[scene],
                )

        return H, make, infer, mvsplat_contracts

    raise ValueError(model_name)


def inverse_span(context: dict) -> float:
    near = context["near"].float()
    far = context["far"].float()
    return float((near.reciprocal() - far.reciprocal()).mean())


def capture_suite(model, tracer, H, infer, base_context, scene, device, scales, state=None):
    ref_span = inverse_span(base_context)

    def capture(context):
        if state is not None:
            state["a"] = inverse_span(context) / ref_span
        tracer.clear()
        infer(model, context, scene, device)
        return tracer.snapshot(), tracer.execution_order(), dict(tracer.endpoints)

    ref, order, endpoints = capture(base_context)
    observations = []
    ratios = {"1.0": 1.0 if state is None else state["a"]}
    for s in scales:
        cur = H.transform(base_context, s)
        got, got_order, got_endpoints = capture(cur)
        if got_order != order:
            raise RuntimeError(f"typed execution order changed at scale {s}")
        if set(got_endpoints) != set(endpoints):
            raise RuntimeError(f"typed endpoint set changed at scale {s}")
        observations.append((float(s), got))
        ratios[str(float(s))] = 1.0 if state is None else state["a"]
    return ref, observations, order, endpoints, ratios


def summarize(rows, threshold):
    from src.contract_trace import first_failing_typed_port, rows_to_dict

    first = first_failing_typed_port(rows, semantic_gap_threshold=threshold)
    return {
        "first_failure": None if first is None else {
            "execution_index": first.execution_index,
            "contract_name": first.endpoint.contract_name,
            "repair_group": first.endpoint.repair_group,
            "module_path": first.endpoint.module_path,
            "side": first.endpoint.side,
            "label": first.endpoint.label,
            "semantic_exponent": first.endpoint.semantic_exponent,
            "best_fit_exponent": first.best_fit_exponent,
            "best_fit_gap": first.best_fit_gap,
            "semantic_gap": first.semantic_gap,
        },
        "failed_typed_ports": sum(row.failed(threshold) for row in rows),
        "total_typed_ports": len(rows),
        "rows": rows_to_dict(rows, threshold),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat"], required=True)
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.3, 0.8, 1.25, 3.0])
    ap.add_argument("--semantic-gap-threshold", type=float, default=0.05)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    H, make_model, infer, get_contracts = load_backend(args.model)
    from src.contract_trace import ContractPortTracer, failing_repair_groups, fit_contract_ports
    from src.reconstruction_contracts import plan_to_dict
    from src.unit_repair import install_repair, select_contracts_for_groups, synthesize_plan

    scene, context = H.load_context(args.scene_index, args.views)
    model = make_model(device, args.views)
    module_contracts, literal_contracts = get_contracts(model)
    module_contracts = tuple(module_contracts)
    literal_contracts = tuple(literal_contracts)

    raw_tracer = ContractPortTracer(model, module_contracts).install()
    try:
        ref, obs, order, endpoints, raw_ratios = capture_suite(
            model, raw_tracer, H, infer, context, scene, device, args.scales
        )
        raw_rows = fit_contract_ports(endpoints, order, ref, obs)
        raw_summary = summarize(raw_rows, args.semantic_gap_threshold)
        groups = failing_repair_groups(
            raw_rows, semantic_gap_threshold=args.semantic_gap_threshold
        )
    finally:
        raw_tracer.close()

    selected = select_contracts_for_groups(groups, module_contracts)
    plan = synthesize_plan(
        selected,
        literal_contracts,
        source="raw typed-frontier groups + declared dimensionful literals",
    )
    state = {"a": 1.0}
    installed = install_repair(model, plan, lambda: state["a"])
    repaired_tracer = ContractPortTracer(model, module_contracts).install()
    try:
        ref2, obs2, order2, endpoints2, repaired_ratios = capture_suite(
            model,
            repaired_tracer,
            H,
            infer,
            context,
            scene,
            device,
            args.scales,
            state=state,
        )
        repaired_rows = fit_contract_ports(endpoints2, order2, ref2, obs2)
        repaired_summary = summarize(repaired_rows, args.semantic_gap_threshold)
    finally:
        repaired_tracer.close()
        installed.close()

    declared_groups = tuple(dict.fromkeys(
        c.repair_group for c in module_contracts if c.repair_group
    ))
    result = {
        "metadata": {
            "model": "DepthSplat" if args.model == "depthsplat" else "MVSplat",
            "scene": scene,
            "scene_index": args.scene_index,
            "views": args.views,
            "scales": args.scales,
            "semantic_gap_threshold": args.semantic_gap_threshold,
            "selection_uses_hidden_activation_names": False,
            "typed_endpoints_derived_from_module_contracts": True,
            "selection_policy": "all repair groups touched by raw failing typed ports",
            "literal_policy": "all declared nonzero-dimensional literals",
        },
        "raw": raw_summary,
        "automatic_selection": {
            "selected_repair_groups": groups,
            "declared_repair_groups": declared_groups,
            "selected_all_declared_groups": set(groups) == set(declared_groups),
            "selected_contract_names": [c.name for c in selected],
            "plan": plan_to_dict(plan),
        },
        "repaired": repaired_summary,
        "closure": {
            "raw_has_failure": raw_summary["failed_typed_ports"] > 0,
            "repaired_has_zero_failed_typed_ports": repaired_summary["failed_typed_ports"] == 0,
            "compiled_native_identity_by_construction": plan.identity_certificate()["exact_identity_by_construction"],
        },
        "unit_ratios": {"raw": raw_ratios, "repaired": repaired_ratios},
    }

    out = ROOT / "results" / f"audit_compile_{args.model}_scene{args.scene_index}_{args.views}v.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "result": str(out),
        "raw_first_failure": raw_summary["first_failure"],
        "selected_groups": groups,
        "raw_failed_ports": raw_summary["failed_typed_ports"],
        "repaired_failed_ports": repaired_summary["failed_typed_ports"],
        "native_identity_certificate": result["closure"]["compiled_native_identity_by_construction"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

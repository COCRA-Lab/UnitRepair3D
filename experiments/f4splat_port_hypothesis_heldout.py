#!/usr/bin/env python3
"""Held-out search for the semantic output port of F4Splat Gaussian world length.

The physical exponent L^1 is held fixed.  Only the semantic attachment is
unknown: should the declared world-length contract attach to the sibling
``means`` or ``scales`` output of ``encoder.postprocess_3dgs``?  Each candidate
runs through the same real checkpoint, UnitTrace/UnitRepair compiler, exact
native-identity check, typed re-audit, and independent final boundary laws.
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
sys.path.insert(0, str(ROOT / "experiments"))
import f4splat_contract_robustness as R  # noqa: E402
import f4splat_21scene_unit_gcg as H21  # noqa: E402

PREREG = ROOT / "experiments" / "f4splat_port_hypothesis_heldout_prereg.json"
OUT = ROOT / "results" / "f4splat_port_hypothesis_heldout.json"


def restore_certificate(raw: dict):
    checks = tuple(
        R._rv.BoundaryLawCheck(
            name=x["name"],
            passed=x["passed"],
            value=x["value"],
            threshold=x["threshold"],
            detail=x["detail"],
        )
        for x in raw["boundary_checks"]
    )
    return R._rv.certify_repair_candidate(
        native_identity=raw["native_identity"],
        typed_closure=raw["typed_closure"],
        boundary_checks=checks,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--budget-ratio", type=float, default=0.25)
    args = ap.parse_args()

    prereg_bytes = PREREG.read_bytes()
    prereg = json.loads(prereg_bytes)
    scales = [float(x) for x in prereg["unit_scales"]]
    chunk = str(prereg["chunk"])
    scene_key = str(prereg["scene"])

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    examples = H21.load_examples(chunk)
    if scene_key not in examples:
        raise KeyError(f"preregistered scene {scene_key} not present in {chunk}")
    images_cpu, context_indices = H21.context_images(examples[scene_key], scene_key)
    if context_indices != prereg["official_context_indices"]:
        raise AssertionError(
            f"context mismatch: {context_indices} != {prereg['official_context_indices']}"
        )

    model = R.A.F4SplatHubModel.from_pretrained(str(R.A.H.MODEL_DIR), token=None).eval().to(device)
    images = images_cpu.to(device)
    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)

    contracts, literals = R.A._rcontracts.f4splat_contracts(model)
    assert not literals
    scale_contract = next(c for c in contracts if c.repair_group == "f4splat_gaussian_size")
    base_rule = scale_contract.output_paths[0]
    if base_rule.exponent != 1:
        raise AssertionError(f"expected preregistered L1 base type, got L^{base_rule.exponent}")

    with torch.inference_mode():
        reference_scene = model.gaussians_from_encoded(encoded, budget_ratio=args.budget_ratio)
        target0, intr0 = model.make_trajectory(reference_scene, num_frames=12, trajectory="interpolate")
        reference_render = R.A.H.render(model, reference_scene, target0, intr0, unit_scale=1.0)

    candidate_paths = {
        label: tuple(path)
        for label, path in prereg["candidate_output_paths"].items()
    }
    candidates = {}
    certs = {}
    for label, path in candidate_paths.items():
        contract = replace(
            scale_contract,
            name=f"F4Splat L1 candidate attached to {label}",
            output_paths=(replace(base_rule, path=path, label=f"L1 candidate:{label}"),),
        )
        print(f"PORT_HYPOTHESIS {label} path={path}", flush=True)
        result = R.run_variant(
            model,
            encoded,
            reference_scene,
            reference_render,
            (contract,),
            scales,
            args.budget_ratio,
        )
        candidates[label] = result
        certs[label] = restore_certificate(result["certificate"])
        print(
            json.dumps(
                {
                    "candidate": label,
                    "accepted": result["certificate"]["accepted"],
                    "selected_repair_groups": result["selected_repair_groups"],
                    "typed_closure": result["repaired"]["failed_typed_ports"] == 0,
                    "rgb_mae": result["boundary"]["rgb_mae"],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    selection = R._rv.select_unique_hypothesis(certs)
    expected = "scales"
    if not selection.unique or selection.selected_label != expected:
        raise AssertionError(f"failed preregistered port selection: {selection}")

    payload = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "prereg_sha256": hashlib.sha256(prereg_bytes).hexdigest(),
            "model": prereg["model"],
            "chunk": chunk,
            "scene": scene_key,
            "context_indices": context_indices,
            "scales": scales,
            "semantic_exponent_shared_by_all_candidates": 1,
            "candidate_paths": {k: list(v) for k, v in candidate_paths.items()},
            "selection_policy": "exactly one native-identity + typed-closure + independent-boundary-law certificate may pass",
        },
        "selection": selection.to_dict(),
        "expected_selected_label": expected,
        "recovered_correct_port": selection.unique and selection.selected_label == expected,
        "candidates": candidates,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"result": str(OUT), "selection": selection.to_dict()}, indent=2), flush=True)


if __name__ == "__main__":
    main()

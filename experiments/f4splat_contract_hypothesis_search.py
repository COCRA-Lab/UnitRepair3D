#!/usr/bin/env python3
"""Infer an unknown F4Splat Gaussian-scale exponent by executable hypotheses.

The semantic path (Gaussian ``scales``) is given, but its physical exponent is
withheld. We enumerate k in {-2,-1,0,1,2}. Each hypothesis goes through the same
real released checkpoint, UnitTrace/UnitRepair compilation, native-identity
check, typed re-audit, and independent final RGB/means boundary laws. The search
may return a type only when exactly one candidate is certified.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import f4splat_contract_robustness as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-chunk", type=int, default=0, choices=[0, 1])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--budget-ratio", type=float, default=0.25)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    model = R.A.F4SplatHubModel.from_pretrained(str(R.A.H.MODEL_DIR), token=None).eval().to(device)
    images = R.A.H.load_images(args.scene_chunk).to(device)
    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)

    base_contracts, literals = R.A._rcontracts.f4splat_contracts(model)
    assert not literals
    means = next(c for c in base_contracts if not c.repair_group)
    scale_contract = next(c for c in base_contracts if c.repair_group == "f4splat_gaussian_size")
    scale_rule = scale_contract.output_paths[0]

    with torch.inference_mode():
        reference_scene = model.gaussians_from_encoded(encoded, budget_ratio=args.budget_ratio)
        target0, intr0 = model.make_trajectory(reference_scene, num_frames=12, trajectory="interpolate")
        reference_render = R.A.H.render(model, reference_scene, target0, intr0, unit_scale=1.0)

    candidates = {}
    certs = {}
    for exponent in (-2, -1, 0, 1, 2):
        contract = replace(
            scale_contract,
            output_paths=(replace(scale_rule, exponent=exponent),),
        )
        print(f"HYPOTHESIS L^{exponent}", flush=True)
        result = R.run_variant(
            model,
            encoded,
            reference_scene,
            reference_render,
            (means, contract),
            args.scales,
            args.budget_ratio,
        )
        label = f"L^{exponent}"
        candidates[label] = result
        # Reconstruct the certificate object only for generic unique selection.
        c = result["certificate"]
        boundary = tuple(
            R._rv.BoundaryLawCheck(
                name=x["name"],
                passed=x["passed"],
                value=x["value"],
                threshold=x["threshold"],
                detail=x["detail"],
            )
            for x in c["boundary_checks"]
        )
        certs[label] = R._rv.certify_repair_candidate(
            native_identity=c["native_identity"],
            typed_closure=c["typed_closure"],
            boundary_checks=boundary,
        )
        print(json.dumps({
            "candidate": label,
            "accepted": c["accepted"],
            "selected_repair_groups": result["selected_repair_groups"],
            "rgb_mae": result["boundary"]["rgb_mae"],
        }, sort_keys=True), flush=True)

    selection = R._rv.select_unique_hypothesis(certs)
    expected = "L^1"
    if not selection.unique or selection.selected_label != expected:
        raise AssertionError(f"failed to uniquely recover {expected}: {selection}")

    payload = {
        "metadata": {
            "model": "F4Splat released re10k-2view checkpoint",
            "scene_chunk": args.scene_chunk,
            "unknown": "semantic exponent of encoder.postprocess_3dgs output path (0, '*', 'scales')",
            "candidate_exponents": [-2, -1, 0, 1, 2],
            "selection_policy": "unique candidate passing native identity + typed re-audit closure + independent observable boundary laws",
            "scales": args.scales,
        },
        "selection": selection.to_dict(),
        "expected_physical_type": expected,
        "recovered_expected_type": selection.selected_label == expected,
        "candidates": candidates,
    }
    out = ROOT / "results" / f"f4splat_contract_hypothesis_search_scene{args.scene_chunk}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"result": str(out), "selection": selection.to_dict()}, indent=2), flush=True)


if __name__ == "__main__":
    main()

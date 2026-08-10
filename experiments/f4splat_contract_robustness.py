#!/usr/bin/env python3
"""Real-network semantic-contract robustness stress test on F4Splat.

A typed re-audit can be fooled by a wrong semantic type: if Gaussian scales are
incorrectly declared L^0, the raw L^0 behavior looks internally consistent; if
they are incorrectly declared L^2, UnitRepair can enforce that wrong law and the
same wrong contract will then re-audit cleanly.  This experiment checks that a
fail-closed candidate certificate rejects both cases using an independent final
RGB invariance law.

Variants:
  correct                  Gaussian scales are L^1 (the physical contract).
  missing_scale            remove the scale contract entirely.
  scale_L0                 deliberately misdeclare Gaussian scales as L^0.
  scale_L2                 deliberately misdeclare Gaussian scales as L^2.
  scale_L1_on_means_port   keep the correct L^1 exponent but attach the repair
                           contract to the wrong sibling output (means).

All variants run the released F4Splat checkpoint. No third-party source is
modified and every compiled wrapper remains exact identity at native gauge.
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
import audit_compile_f4splat as A  # noqa: E402

_rv = __import__("unitgauge_core.repair_validation", fromlist=["x"])


def make_variants(base_contracts):
    means = next(c for c in base_contracts if not c.repair_group)
    scale = next(c for c in base_contracts if c.repair_group == "f4splat_gaussian_size")
    rule = scale.output_paths[0]
    wrong_port = replace(
        scale,
        name="F4Splat deliberately misplaced Gaussian-size contract",
        output_paths=(
            replace(
                rule,
                path=(0, "*", "means"),
                label="Gaussian scales L1 deliberately attached to means port",
            ),
        ),
    )
    return {
        "correct": (means, scale),
        "missing_scale": (means,),
        "scale_L0": (means, replace(scale, output_paths=(replace(rule, exponent=0),))),
        "scale_L2": (means, replace(scale, output_paths=(replace(rule, exponent=2),))),
        # Do not also include the ordinary diagnostic means contract here: this
        # variant is specifically a one-port location hypothesis.  The L1
        # exponent itself remains correct; only its semantic attachment is wrong.
        "scale_L1_on_means_port": (wrong_port,),
    }


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((actual.float() - expected.float()).reshape(-1))
    den = torch.linalg.vector_norm(expected.float().reshape(-1)).clamp_min(1e-12)
    return float((num / den).item())


def capture_orbit(model, contracts, encoded, scales, budget_ratio):
    tracer = A.ContractPortTracer(model, contracts).install()
    try:
        ref_scene, ref, order, endpoints = A.capture(model, tracer, encoded, budget_ratio)
        observations = []
        scenes = {}
        for s in scales:
            scene, values, got_order, got_endpoints = A.capture(
                model, tracer, A.H.scaled_encoded(encoded, s), budget_ratio
            )
            if got_order != order or set(got_endpoints) != set(endpoints):
                raise RuntimeError(f"typed endpoint topology changed at scale {s}")
            observations.append((float(s), values))
            scenes[float(s)] = scene
        rows, summary = A.fit_summary(endpoints, order, ref, observations, 0.05)
        groups = A._ctrace.failing_repair_groups(rows, semantic_gap_threshold=0.05)
        return ref_scene, scenes, summary, groups
    finally:
        tracer.close()


def run_variant(model, encoded, reference_scene, reference_render, contracts, scales, budget_ratio):
    _, raw_scenes, raw_summary, groups = capture_orbit(
        model, contracts, encoded, scales, budget_ratio
    )
    selected = A._urepair.select_contracts_for_groups(groups, contracts)
    plan = A._urepair.synthesize_plan(
        selected, (), source="semantic-contract robustness stress candidate"
    )

    state = {"a": 1.0}
    installed = A._urepair.install_repair(model, plan, lambda: state["a"])
    tracer = A.ContractPortTracer(model, contracts).install()
    try:
        state["a"] = 1.0
        rep_ref_scene, rep_ref, order, endpoints = A.capture(
            model, tracer, encoded, budget_ratio
        )
        native_diffs = A.scene_native_diffs(reference_scene, rep_ref_scene)
        observations = []
        repaired_scenes = {}
        for s in scales:
            state["a"] = 1.0 / float(s)
            scene, values, got_order, got_endpoints = A.capture(
                model, tracer, A.H.scaled_encoded(encoded, s), budget_ratio
            )
            if got_order != order or set(got_endpoints) != set(endpoints):
                raise RuntimeError(f"repaired endpoint topology changed at scale {s}")
            observations.append((float(s), values))
            repaired_scenes[float(s)] = scene
        rows, repaired_summary = A.fit_summary(endpoints, order, rep_ref, observations, 0.05)
    finally:
        tracer.close()
        installed.close()

    rgb_mae = {}
    means_rel_l2 = {}
    for s, scene in repaired_scenes.items():
        with torch.inference_mode():
            target, intr = model.make_trajectory(scene, num_frames=12, trajectory="interpolate")
            image = A.H.render(model, scene, target, intr, unit_scale=s)
        rgb_mae[str(s)] = A.H.mae(image, reference_render)
        means_rel_l2[str(s)] = relative_l2(
            scene.gaussians[0].means,
            reference_scene.gaussians[0].means * float(s),
        )

    max_rgb = max(rgb_mae.values())
    max_means = max(means_rel_l2.values())
    native_exact = all(v == 0.0 for v in native_diffs.values())
    typed_closure = repaired_summary["failed_typed_ports"] == 0
    cert = _rv.certify_repair_candidate(
        native_identity=native_exact,
        typed_closure=typed_closure,
        boundary_checks=(
            _rv.BoundaryLawCheck(
                "rendered_RGB_L0",
                max_rgb < 1e-5,
                value=max_rgb,
                threshold=1e-5,
                detail="max MAE versus native rendering over passive unit actions",
            ),
            _rv.BoundaryLawCheck(
                "Gaussian_means_L1",
                max_means < 1e-6,
                value=max_means,
                threshold=1e-6,
                detail="max relative L2 after expected L1 scaling",
            ),
        ),
    )
    return {
        "raw": raw_summary,
        "selected_repair_groups": list(groups),
        "plan": A._rcontracts.plan_to_dict(plan),
        "repaired": repaired_summary,
        "native_identity_max_abs": native_diffs,
        "boundary": {
            "rgb_mae": rgb_mae,
            "means_relative_l2": means_rel_l2,
        },
        "certificate": cert.to_dict(),
    }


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
    model = A.F4SplatHubModel.from_pretrained(str(A.H.MODEL_DIR), token=None).eval().to(device)
    images = A.H.load_images(args.scene_chunk).to(device)
    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)

    base_contracts, literals = A._rcontracts.f4splat_contracts(model)
    assert not literals
    variants = make_variants(base_contracts)

    # One untouched native reference is shared by all candidate contracts.
    with torch.inference_mode():
        reference_scene = model.gaussians_from_encoded(encoded, budget_ratio=args.budget_ratio)
        target0, intr0 = model.make_trajectory(reference_scene, num_frames=12, trajectory="interpolate")
        reference_render = A.H.render(model, reference_scene, target0, intr0, unit_scale=1.0)

    results = {}
    for name, contracts in variants.items():
        print(f"VARIANT {name}", flush=True)
        results[name] = run_variant(
            model,
            encoded,
            reference_scene,
            reference_render,
            contracts,
            args.scales,
            args.budget_ratio,
        )
        print(json.dumps({
            "variant": name,
            "selected": results[name]["selected_repair_groups"],
            "typed_closure": results[name]["repaired"]["failed_typed_ports"] == 0,
            "accepted": results[name]["certificate"]["accepted"],
            "reasons": results[name]["certificate"]["rejection_reasons"],
            "rgb_mae": results[name]["boundary"]["rgb_mae"],
        }, sort_keys=True), flush=True)

    expected = {
        "correct": True,
        "missing_scale": False,
        "scale_L0": False,
        "scale_L2": False,
        "scale_L1_on_means_port": False,
    }
    observed = {k: bool(v["certificate"]["accepted"]) for k, v in results.items()}
    if observed != expected:
        raise AssertionError(f"unexpected certificate decisions: {observed} != {expected}")

    out = ROOT / "results" / f"f4splat_contract_robustness_scene{args.scene_chunk}.json"
    payload = {
        "metadata": {
            "model": "F4Splat released re10k-2view checkpoint",
            "scene_chunk": args.scene_chunk,
            "scales": args.scales,
            "budget_ratio": args.budget_ratio,
            "stress_test": "deliberate semantic contract omission/misspecification",
            "acceptance_policy": "native identity AND typed re-audit closure AND independent observable boundary laws",
        },
        "expected_acceptance": expected,
        "observed_acceptance": observed,
        "all_decisions_correct": observed == expected,
        "variants": results,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"result": str(out), "observed": observed}, indent=2), flush=True)


if __name__ == "__main__":
    main()

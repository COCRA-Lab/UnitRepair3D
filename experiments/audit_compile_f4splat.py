#!/usr/bin/env python3
"""Contract audit -> UnitRepair compile -> render validation for F4Splat.

F4Splat is pose-free: images do not expose an external metric camera gauge.
The legal passive unit intervention is therefore performed at its predicted
backbone 3D gauge, before the frozen Gaussian postprocess.  Predicted points and
camera translations are rescaled together while visual/GS features stay fixed.

Sparse contracts declare two facts at ``encoder.postprocess_3dgs``:
  * Gaussian means are L^1 (diagnostic only; they should already pass).
  * Gaussian scales are L^1 (repairable).
The raw typed orbit selects its own failing repair groups. UnitRepair then wraps
only those contracts. No F4Splat source file is edited.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

# The project and F4Splat both use a top-level package called `src`. Load the
# UnitGauge core under a private package alias so F4Splat can keep its released
# imports unchanged.
_pkg = types.ModuleType("unitgauge_core")
_pkg.__path__ = [str(ROOT / "src")]
sys.modules["unitgauge_core"] = _pkg
ContractPortTracer = importlib.import_module("unitgauge_core.contract_trace").ContractPortTracer
_ctrace = importlib.import_module("unitgauge_core.contract_trace")
_rcontracts = importlib.import_module("unitgauge_core.reconstruction_contracts")
_urepair = importlib.import_module("unitgauge_core.unit_repair")

sys.path.insert(0, str(ROOT / "experiments"))
import probe_f4splat_internal_unit_gcg as H  # noqa: E402
from src.model.f4splat_hub import F4SplatHubModel  # noqa: E402


def capture(model, tracer, encoded, budget_ratio):
    tracer.clear()
    with torch.inference_mode():
        scene = model.gaussians_from_encoded(encoded, budget_ratio=budget_ratio)
    return scene, tracer.snapshot(), tracer.execution_order(), dict(tracer.endpoints)


def fit_summary(endpoints, order, ref, obs, threshold):
    rows = _ctrace.fit_contract_ports(endpoints, order, ref, obs)
    first = _ctrace.first_failing_typed_port(rows, semantic_gap_threshold=threshold)
    return rows, {
        "failed_typed_ports": sum(r.failed(threshold) for r in rows),
        "total_typed_ports": len(rows),
        "first_failure": None if first is None else {
            "contract_name": first.endpoint.contract_name,
            "repair_group": first.endpoint.repair_group,
            "side": first.endpoint.side,
            "label": first.endpoint.label,
            "semantic_exponent": first.endpoint.semantic_exponent,
            "best_fit_exponent": first.best_fit_exponent,
            "semantic_gap": first.semantic_gap,
        },
        "rows": _ctrace.rows_to_dict(rows, threshold),
    }


def max_abs(a, b):
    return float((a.float() - b.float()).abs().max().item())


def scene_native_diffs(a, b):
    ga, gb = a.gaussians[0], b.gaussians[0]
    return {
        "means": max_abs(ga.means, gb.means),
        "scales": max_abs(ga.scales, gb.scales),
        "opacities": max_abs(ga.opacities, gb.opacities),
        "harmonics": max_abs(ga.harmonics, gb.harmonics),
        "context_translation": max_abs(a.context_c2w[..., :3, 3], b.context_c2w[..., :3, 3]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-chunk", type=int, choices=[0, 1], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 2.0, 4.0])
    ap.add_argument("--budget-ratio", type=float, default=0.25)
    ap.add_argument("--num-frames", type=int, default=12)
    ap.add_argument("--semantic-gap-threshold", type=float, default=0.05)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    model = F4SplatHubModel.from_pretrained(str(H.MODEL_DIR), token=None).eval().to(device)
    images = H.load_images(args.scene_chunk).to(device)
    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)

    contracts, literals = _rcontracts.f4splat_contracts(model)
    assert not literals

    # Raw typed audit and raw render readout.
    raw_tracer = ContractPortTracer(model, contracts).install()
    try:
        raw_ref_scene, raw_ref, order, endpoints = capture(
            model, raw_tracer, encoded, args.budget_ratio
        )
        raw_obs = []
        raw_scenes = {}
        for s in args.scales:
            scene, values, got_order, got_endpoints = capture(
                model, raw_tracer, H.scaled_encoded(encoded, s), args.budget_ratio
            )
            if got_order != order or set(got_endpoints) != set(endpoints):
                raise RuntimeError(f"typed endpoint topology changed at scale {s}")
            raw_obs.append((float(s), values))
            raw_scenes[float(s)] = scene
        raw_rows, raw_summary = fit_summary(
            endpoints, order, raw_ref, raw_obs, args.semantic_gap_threshold
        )
        selected_groups = _ctrace.failing_repair_groups(
            raw_rows, semantic_gap_threshold=args.semantic_gap_threshold
        )
    finally:
        raw_tracer.close()

    selected = _urepair.select_contracts_for_groups(selected_groups, contracts)
    plan = _urepair.synthesize_plan(
        selected, literals, source="F4Splat raw internal-gauge typed frontier"
    )

    # Render raw reference/cases before installing repair. Renderer itself is
    # canonicalized by the near-plane length exactly as in the existing probe.
    with torch.inference_mode():
        target0, intr0 = model.make_trajectory(
            raw_ref_scene, num_frames=args.num_frames, trajectory="interpolate"
        )
        render0 = H.render(model, raw_ref_scene, target0, intr0, unit_scale=1.0)
    raw_render = {}
    for s, scene in raw_scenes.items():
        with torch.inference_mode():
            target, intr = model.make_trajectory(
                scene, num_frames=args.num_frames, trajectory="interpolate"
            )
            image = H.render(model, scene, target, intr, unit_scale=s)
        raw_render[str(s)] = {
            "mae": H.mae(image, render0),
            "psnr": H.psnr(image, render0),
        }

    # Compile and re-audit the same physical ports.
    state = {"a": 1.0}
    installed = _urepair.install_repair(model, plan, lambda: state["a"])
    repaired_tracer = ContractPortTracer(model, contracts).install()
    try:
        state["a"] = 1.0
        rep_ref_scene, rep_ref, order2, endpoints2 = capture(
            model, repaired_tracer, encoded, args.budget_ratio
        )
        native_diffs = scene_native_diffs(raw_ref_scene, rep_ref_scene)
        rep_obs = []
        repaired_render = {}
        compiler_vs_manual = {}
        for s in args.scales:
            state["a"] = 1.0 / float(s)
            scene, values, got_order, got_endpoints = capture(
                model, repaired_tracer, H.scaled_encoded(encoded, s), args.budget_ratio
            )
            if got_order != order2 or set(got_endpoints) != set(endpoints2):
                raise RuntimeError(f"repaired typed endpoint topology changed at scale {s}")
            rep_obs.append((float(s), values))

            manual = H.repair_scene_scales(raw_scenes[float(s)], float(s))
            compiler_vs_manual[str(s)] = scene_native_diffs(manual, scene)
            with torch.inference_mode():
                target, intr = model.make_trajectory(
                    scene, num_frames=args.num_frames, trajectory="interpolate"
                )
                image = H.render(model, scene, target, intr, unit_scale=float(s))
            repaired_render[str(s)] = {
                "mae": H.mae(image, render0),
                "psnr": H.psnr(image, render0),
            }

        rep_rows, rep_summary = fit_summary(
            endpoints2, order2, rep_ref, rep_obs, args.semantic_gap_threshold
        )
    finally:
        repaired_tracer.close()
        installed.close()

    declared_groups = tuple(dict.fromkeys(c.repair_group for c in contracts if c.repair_group))
    result = {
        "metadata": {
            "model": "F4Splat",
            "scene_chunk": args.scene_chunk,
            "scales": args.scales,
            "budget_ratio": args.budget_ratio,
            "num_frames": args.num_frames,
            "protocol": "passive rescaling of predicted internal backbone 3D gauge",
            "selection_uses_hidden_activation_names": False,
            "third_party_modified": False,
        },
        "raw": raw_summary,
        "automatic_selection": {
            "selected_repair_groups": selected_groups,
            "declared_repair_groups": declared_groups,
            "selected_all_declared_groups": set(selected_groups) == set(declared_groups),
            "selected_contract_names": [c.name for c in selected],
            "plan": _rcontracts.plan_to_dict(plan),
        },
        "repaired": rep_summary,
        "native_identity": {
            "max_abs_by_field": native_diffs,
            "all_exact": all(v == 0.0 for v in native_diffs.values()),
            "algebraic_certificate": plan.identity_certificate(),
        },
        "compiler_vs_manual": {
            "max_abs_by_scale_field": compiler_vs_manual,
            "all_exact": all(
                v == 0.0
                for per_scale in compiler_vs_manual.values()
                for v in per_scale.values()
            ),
        },
        "render": {
            "raw": raw_render,
            "repaired": repaired_render,
        },
        "closure": {
            "raw_has_failure": raw_summary["failed_typed_ports"] > 0,
            "repaired_has_zero_failed_typed_ports": rep_summary["failed_typed_ports"] == 0,
            "raw_means_contract_passes": all(
                not r["failed"] for r in raw_summary["rows"] if r["label"] == "Gaussian means"
            ),
            "raw_scales_contract_fails": all(
                r["failed"] for r in raw_summary["rows"] if r["label"] == "Gaussian scales"
            ),
            "compiled_native_identity_by_construction": plan.identity_certificate()["exact_identity_by_construction"],
        },
    }
    out = ROOT / "results" / f"audit_compile_f4splat_scene{args.scene_chunk}_2v.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "result": str(out),
        "raw_first_failure": raw_summary["first_failure"],
        "selected_groups": selected_groups,
        "raw_failed_ports": raw_summary["failed_typed_ports"],
        "repaired_failed_ports": rep_summary["failed_typed_ports"],
        "native_identity_exact": result["native_identity"]["all_exact"],
        "compiler_vs_manual_exact": result["compiler_vs_manual"]["all_exact"],
        "raw_render_mae": {k: v["mae"] for k, v in raw_render.items()},
        "repaired_render_mae": {k: v["mae"] for k, v in repaired_render.items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

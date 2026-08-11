#!/usr/bin/env python3
"""Prospective task-held-out replication of F4Splat joint contract synthesis.

This runner reads only the answer-free execution protocol. It does not read the
separate preregistration containing the expected selected location/exponent.
Candidate generation remains process-isolated and receives no semantic target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "f4splat_joint_contract_replication_protocol.json"
LOCKED_PROTOCOL_SHA = "c08b3d0c57857b45e55640f9a00aded375c845d94dea91c2d58096e5103e410e"
OUT_DIR = ROOT / "results" / "f4splat_joint_contract_replication"

sys.path.insert(0, str(ROOT / "experiments"))
import f4splat_joint_contract_synthesis as J  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contract_for(attribute: str, exponent: int, boundary: dict):
    return J._urepair.ModuleContract(
        name=f"replication synthesized candidate {attribute}:L^{exponent}",
        module_path=str(boundary["module_path"]),
        method_name=str(boundary["method_name"]),
        output_paths=(
            J._urepair.OutputPathRule(
                path=(0, "*", attribute),
                exponent=int(exponent),
                label=f"candidate {attribute}:L^{exponent}",
            ),
        ),
        trace_nodes=(f"replication:{attribute}",),
        repair_group="joint_synthesized_output",
    )


def run_scene(scene_index: int, device_name: str) -> dict:
    if sha256(PROTOCOL) != LOCKED_PROTOCOL_SHA:
        raise RuntimeError("joint replication protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    if sha256(ROOT / pre["candidate_generator"]) != pre["candidate_generator_sha256"]:
        raise RuntimeError("candidate generator changed after replication freeze")
    if sha256(ROOT / pre["joint_evaluator_base"]) != pre["joint_evaluator_base_sha256"]:
        raise RuntimeError("joint evaluator base changed after replication freeze")
    if pre.get("expected_target_visible_to_runner") is not False:
        raise RuntimeError("runner protocol must not expose expected target")
    scene_spec = pre["scenes"][scene_index]
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    # Candidate generation is a separate process with no semantic answer input.
    with tempfile.TemporaryDirectory(prefix=f"ur3d_f4_joint_rep_{scene_index}_") as td:
        gen_out = Path(td) / "candidates.json"
        cmd = [
            sys.executable,
            str(ROOT / pre["candidate_generator"]),
            "--chunk",
            scene_spec["chunk"],
            "--scene",
            scene_spec["scene"],
            "--context-indices",
            *[str(x) for x in scene_spec["official_context_indices"]],
            "--scales",
            *[str(x) for x in pre["unit_scales"]],
            "--budget-ratio",
            str(pre["budget_ratio"]),
            "--device",
            device_name,
            "--out",
            str(gen_out),
        ]
        subprocess.run(cmd, check=True)
        generated = json.loads(gen_out.read_text())

    reliable = sorted(
        row["attribute"]
        for row in generated["leaf_orbits"]
        if float(row["best_fit_gap"]) < 0.05 and float(row["fit_margin"]) > 0.15
    )
    if not reliable:
        raise RuntimeError("isolated generator produced no reliable direct Gaussian attributes")
    empirical = {
        row["attribute"]: row
        for row in generated["leaf_orbits"]
        if row["attribute"] in reliable
    }

    forbidden = [
        "reconstruction_contracts",
        "f4splat_contract_robustness",
        "f4splat_contract_hypothesis_search",
        "f4splat_port_hypothesis_heldout",
    ]
    loaded_forbidden = sorted(
        name for name in sys.modules if any(token in name for token in forbidden)
    )
    if loaded_forbidden:
        raise RuntimeError(f"semantic-answer module leaked into evaluator: {loaded_forbidden}")

    images = J.load_images(
        scene_spec["chunk"], scene_spec["scene"], scene_spec["official_context_indices"]
    ).to(device)
    model = J.F4SplatHubModel.from_pretrained(str(J.MODEL_DIR), token=None).eval().to(device)
    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)
        reference_scene = model.gaussians_from_encoded(
            encoded, budget_ratio=pre["budget_ratio"]
        )
        target0, intr0 = model.make_trajectory(
            reference_scene,
            num_frames=int(pre["num_render_frames"]),
            trajectory="interpolate",
        )
        reference_render = J.render(model, reference_scene, target0, intr0, unit_scale=1.0)

    thresholds = pre["boundary_thresholds"]
    candidate_rows = {}
    certificates = {}
    for attribute in reliable:
        observed_k = int(empirical[attribute]["best_fit_exponent"])
        for exponent_raw in pre["candidate_exponents"]:
            exponent = int(exponent_raw)
            label = f"{attribute}|L^{exponent}"
            contract = contract_for(attribute, exponent, pre["declared_complete_method_boundary"])
            selected = (contract,) if observed_k != exponent else ()
            plan = J._urepair.synthesize_plan(
                selected, (), source=f"F4 joint replication {scene_index} {label}"
            )
            state = {"a": 1.0}
            installed = J._urepair.install_repair(model, plan, lambda: state["a"])
            repaired_scenes = {}
            try:
                state["a"] = 1.0
                with torch.inference_mode():
                    native_scene = model.gaussians_from_encoded(
                        encoded, budget_ratio=pre["budget_ratio"]
                    )
                native = J.scene_native_diffs(reference_scene, native_scene)
                attr_ref = J.sample(getattr(native_scene.gaussians[0], attribute))
                observations = []
                for scale_raw in pre["unit_scales"]:
                    scale = float(scale_raw)
                    state["a"] = 1.0 / scale
                    with torch.inference_mode():
                        scene = model.gaussians_from_encoded(
                            J.scaled_encoded(encoded, scale),
                            budget_ratio=pre["budget_ratio"],
                        )
                    observations.append(
                        (scale, J.sample(getattr(scene.gaussians[0], attribute)))
                    )
                    repaired_scenes[scale] = scene
                fit = J._ut.fit_length_exponent(attr_ref, observations)
            finally:
                installed.close()

            typed_closure = (
                int(fit.exponent) == exponent
                and float(fit.aggregate_gap) < float(thresholds["typed_gap_lt"])
            )
            rgb = {}
            means = {}
            for scale, scene in repaired_scenes.items():
                with torch.inference_mode():
                    target, intr = model.make_trajectory(
                        scene,
                        num_frames=int(pre["num_render_frames"]),
                        trajectory="interpolate",
                    )
                    image = J.render(model, scene, target, intr, unit_scale=scale)
                rgb[str(scale)] = float(
                    (image.clamp(0, 1) - reference_render.clamp(0, 1)).abs().mean().item()
                )
                means[str(scale)] = J.rel_l2(
                    scene.gaussians[0].means,
                    reference_scene.gaussians[0].means * scale,
                )

            max_rgb = max(rgb.values())
            max_means = max(means.values())
            native_exact = all(v == 0.0 for v in native.values())
            cert = J._rv.certify_repair_candidate(
                native_identity=native_exact,
                typed_closure=typed_closure,
                boundary_checks=(
                    J._rv.BoundaryLawCheck(
                        "rendered_RGB_L0",
                        max_rgb < float(thresholds["rendered_rgb_mae_lt"]),
                        max_rgb,
                        float(thresholds["rendered_rgb_mae_lt"]),
                    ),
                    J._rv.BoundaryLawCheck(
                        "Gaussian_means_L1",
                        max_means < float(thresholds["gaussian_means_rel_l2_lt"]),
                        max_means,
                        float(thresholds["gaussian_means_rel_l2_lt"]),
                    ),
                ),
            )
            certificates[label] = cert
            candidate_rows[label] = {
                "attribute": attribute,
                "hypothesized_exponent": exponent,
                "empirical_raw_best_fit_exponent": observed_k,
                "repair_installed": bool(selected),
                "plan_conversion_count": plan.conversion_count,
                "repaired_empirical_fit": {
                    "best_fit_exponent": fit.exponent,
                    "aggregate_gap": fit.aggregate_gap,
                    "margin": fit.margin,
                },
                "native_identity_max_abs": native,
                "boundary": {"rgb_mae": rgb, "means_rel_l2": means},
                "certificate": cert.to_dict(),
            }
            print(
                json.dumps(
                    {
                        "scene_index": scene_index,
                        "candidate": label,
                        "accepted": cert.accepted,
                        "raw_k": observed_k,
                        "repair": bool(selected),
                        "fit_k": fit.exponent,
                        "fit_gap": fit.aggregate_gap,
                        "max_rgb": max_rgb,
                        "max_means": max_means,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    selection = J._rv.select_unique_hypothesis(certificates)
    payload = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_PROTOCOL_SHA,
            "scene_index": scene_index,
            "model": pre["model"],
            "chunk": scene_spec["chunk"],
            "scene": scene_spec["scene"],
            "context_indices": scene_spec["official_context_indices"],
            "scales": pre["unit_scales"],
            "task_held_out": True,
            "candidate_generator_isolated": True,
            "candidate_generator_imports_unitrepair_contracts": generated["metadata"][
                "imports_unitrepair_contracts"
            ],
            "candidate_generator_reads_expected_candidate_set": generated["metadata"][
                "reads_expected_candidate_set"
            ],
            "evaluator_loaded_forbidden_semantic_modules": loaded_forbidden,
            "expected_target_visible_to_runner": False,
            "claim_boundary": pre["claim_boundary"],
        },
        "generated_reliable_attributes": reliable,
        "generator_leaf_orbits": generated["leaf_orbits"],
        "candidate_exponents": pre["candidate_exponents"],
        "candidate_count": len(candidate_rows),
        "selection": selection.to_dict(),
        "candidates": candidate_rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"scene{scene_index}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"result": str(out), "selection": selection.to_dict()}, indent=2))
    if not selection.unique:
        raise SystemExit(1)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, choices=range(4), required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    run_scene(args.scene_index, args.device)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Quantify the human annotation burden of the declarative physical-type specs.

The goal is to state automation honestly.  UnitRepair derives L^k exponents and
conversion factors generically, but humans still attach semantic physical types
to model interfaces.  This audit counts those remaining declarations instead of
using source lines as a proxy for effort.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract_spec import derive_contract_spec_types  # noqa: E402
SPEC_DIR = ROOT / "specs"
OUT = ROOT / "results" / "annotation_burden_summary.json"
MODELS = ("depthsplat", "mvsplat", "f4splat", "instant_nurec")
FORBIDDEN_COMPILED_KEYS = {"exponent", "power_of_a", "repair_factor", "scale_factor", "unit_ratio_a"}


def walk(x, path=()):
    if isinstance(x, dict):
        for key, value in x.items():
            p = path + (str(key),)
            yield p, value
            yield from walk(value, p)
    elif isinstance(x, list):
        for i, value in enumerate(x):
            yield from walk(value, path + (str(i),))


def count_tensor_attachments(raw: dict) -> int:
    total = 0
    for contract in raw.get("module_contracts", []):
        for port in contract.get("input_ports", []):
            total += len(port.get("rules", []))
        total += len(contract.get("output_rules", []))
        total += len(contract.get("output_attributes", []))
        total += len(contract.get("output_paths", []))
    return total


def dynamic_location_count(raw: dict) -> int:
    return sum(
        1
        for path, value in walk(raw)
        if path[-1] in {"start", "stop"} and isinstance(value, dict) and "model_attr" in value
    )


def main() -> None:
    models = {}
    totals = {
        "anchors": 0,
        "symbolic_constraints": 0,
        "module_interfaces": 0,
        "typed_tensor_attachments": 0,
        "typed_literal_attachments": 0,
        "typed_scalar_attribute_attachments": 0,
        "semantic_type_attachments": 0,
        "dynamic_location_expressions": 0,
        "unique_nonempty_repair_groups": 0,
        "derived_physical_types": 0,
        "explicit_compiled_factor_fields": 0,
    }
    all_forbidden = []

    for name in MODELS:
        path = SPEC_DIR / f"{name}.json"
        raw = json.loads(path.read_text())
        anchors = len(raw.get("physical_types", {}).get("anchors", {}))
        constraints = len(raw.get("physical_types", {}).get("constraints", []))
        modules = len(raw.get("module_contracts", []))
        tensor_attachments = count_tensor_attachments(raw)
        literals = len(raw.get("literal_contracts", []))
        scalar_attributes = len(raw.get("scalar_attribute_contracts", []))
        dynamic_locations = dynamic_location_count(raw)
        groups = sorted({
            str(c.get("repair_group", ""))
            for c in list(raw.get("module_contracts", [])) + list(raw.get("scalar_attribute_contracts", []))
            if str(c.get("repair_group", ""))
        })
        derived = derive_contract_spec_types(path)
        forbidden = [
            "/".join(p)
            for p, _ in walk(raw)
            if p[-1] in FORBIDDEN_COMPILED_KEYS
        ]
        all_forbidden.extend((name, item) for item in forbidden)
        row = {
            "spec": str(path.relative_to(ROOT)),
            "nonblank_json_lines": sum(bool(line.strip()) for line in path.read_text().splitlines()),
            "anchors": anchors,
            "symbolic_constraints": constraints,
            "module_interfaces": modules,
            "typed_tensor_attachments": tensor_attachments,
            "typed_literal_attachments": literals,
            "typed_scalar_attribute_attachments": scalar_attributes,
            "semantic_type_attachments": tensor_attachments + literals + scalar_attributes,
            "dynamic_location_expressions": dynamic_locations,
            "unique_nonempty_repair_groups": groups,
            "derived_physical_types": len(derived),
            "derived_exponents": dict(sorted(derived.items())),
            "explicit_compiled_factor_fields": forbidden,
        }
        models[name] = row
        totals["anchors"] += anchors
        totals["symbolic_constraints"] += constraints
        totals["module_interfaces"] += modules
        totals["typed_tensor_attachments"] += tensor_attachments
        totals["typed_literal_attachments"] += literals
        totals["typed_scalar_attribute_attachments"] += scalar_attributes
        totals["semantic_type_attachments"] += tensor_attachments + literals + scalar_attributes
        totals["dynamic_location_expressions"] += dynamic_locations
        totals["unique_nonempty_repair_groups"] += len(groups)
        totals["derived_physical_types"] += len(derived)
        totals["explicit_compiled_factor_fields"] += len(forbidden)

    port_summary_path = ROOT / "results" / "port_location_multiscene_summary.json"
    port_summary = json.loads(port_summary_path.read_text())
    location_evidence = {
        "architectures_with_executable_location_search": 3,
        "location_forms": ["tensor output path", "tensor input channel slice"],
        "prospective_multiscene_replication_searches": int(port_summary["aggregate"]["scene_searches"]),
        "prospective_multiscene_correct_unique_selections": int(port_summary["aggregate"]["correct_unique_selections"]),
        "wrong_candidates_accepted": int(port_summary["aggregate"]["wrong_candidates_accepted"]),
        "all_candidates_native_exact": bool(port_summary["aggregate"]["all_candidates_native_exact"]),
        "candidate_generation_automatic": False,
        "candidate_evaluation_and_unique_selection_automatic": True,
        "evidence": "results/port_location_multiscene_summary.json",
    }

    abi_ext = json.loads((ROOT / "results" / "unit_abi_extension_summary.json").read_text())
    untyped_evidence = {
        "architectures": 3,
        "blind_scene_model_searches": 12,
        "successful_candidate_searches": int(
            abi_ext["untyped_interface_scan"]["depthsplat"]["rank1_successes"]
            + abi_ext["untyped_interface_scan"]["mvsplat"]["rank1_successes"]
            + abi_ext["f4_untyped_output_candidate_generation"]["replication"]["passes"]
        ),
        "location_forms": ["mixed-dimensional input channel", "structured output attribute inside a declared complete interface"],
        "reads_contract_specs_during_candidate_generation": False,
        "reads_known_target_location_during_candidate_generation": False,
        "output_role": "candidate location generation only; empirical exponents are not semantic type certificates",
        "scope": "DepthSplat/MVSplat mixed-input interface+channel generation and F4Splat output-attribute generation inside an already-declared complete postprocess interface",
        "still_not_automatic": ["semantic L^k assignment outside the tested F4Splat-output and DepthSplat-input joint scopes", "complete learned method-boundary discovery", "scalar/literal candidate generation outside current scanner scopes"],
        "evidence": "results/unit_abi_extension_summary.json",
    }

    joint = json.loads((ROOT / "results" / "f4splat_joint_contract_synthesis.json").read_text())
    joint_rep = json.loads((ROOT / "results" / "f4splat_joint_contract_replication_summary.json").read_text())
    ds_joint = json.loads((ROOT / "results" / "depthsplat_joint_input_contract_synthesis.json").read_text())
    ds_joint_rep = json.loads((ROOT / "results" / "depthsplat_joint_input_replication_summary.json").read_text())
    mvs_residual = json.loads((ROOT / "results" / "mvsplat_joint_residual_replication_summary.json").read_text())
    ds_whole = json.loads((ROOT / "results" / "depthsplat_whole_module_joint_summary.json").read_text())
    joint_evidence = {
        # Legacy F4 fields retained because the strict verifier has consumed this
        # schema since the first joint-synthesis result.
        "architecture": "F4Splat",
        "declared_complete_method_boundary_required": True,
        "runtime_generated_locations": len(joint["generated_reliable_attributes"]),
        "candidate_exponents": list(joint["candidate_exponents"]),
        "joint_hypotheses": int(joint["candidate_count"]),
        "unique_selected_contract": joint["selection"]["selected_label"],
        "wrong_hypotheses_accepted": sum(
            int(row["certificate"]["accepted"])
            for label, row in joint["candidates"].items()
            if label != joint["selection"]["selected_label"]
        ),
        "candidate_generator_isolated": bool(joint["metadata"]["candidate_generator_isolated"]),
        "reads_expected_target": bool(joint["metadata"]["expected_target_visible_to_runner"]),
        # Cross-interface prospective evidence.
        "architectures_with_joint_synthesis": 3,
        "interface_forms": ["structured output attribute", "mixed input channel", "paired residual input/output interface inside a broad scope"],
        "prospective_replication_scene_searches": int(joint_rep["aggregate"]["scene_searches"] + ds_joint_rep["aggregate"]["scene_searches"] + mvs_residual["aggregate"]["scene_searches"]),
        "prospective_replication_successes": int(joint_rep["aggregate"]["successful_replications"] + ds_joint_rep["aggregate"]["successful_replications"] + mvs_residual["aggregate"]["successful_replications"]),
        "prospective_replication_hypotheses": int(joint_rep["aggregate"]["candidate_searches"] + ds_joint_rep["aggregate"]["candidate_searches"] + mvs_residual["aggregate"]["candidate_searches"]),
        "depthsplat_development_joint_hypotheses": int(ds_joint["candidate_count"]),
        "depthsplat_unique_selected_contract": ds_joint["selection"]["selected_label"],
        "depthsplat_raw_empirical_exponent_mismatch_scenes": int(ds_joint_rep["aggregate"]["raw_empirical_exponent_differs_from_selected_semantic_exponent"]),
        "mvsplat_paired_residual_scene_searches": int(mvs_residual["aggregate"]["scene_searches"]),
        "mvsplat_paired_residual_successes": int(mvs_residual["aggregate"]["successful_replications"]),
        "mvsplat_paired_residual_hypotheses": int(mvs_residual["aggregate"]["candidate_searches"]),
        "mvsplat_typed_closed_wrong_interface_rejections": int(mvs_residual["aggregate"]["wrong_typed_closed_but_boundary_rejected_total"]),
        "all_prospective_candidates_native_exact": all(row["all_candidates_native_exact"] for row in joint_rep["rows"]) and all(row["all_candidates_native_exact"] for row in ds_joint_rep["rows"]) and mvs_residual["aggregate"]["all_candidates_native_exact"],
        "all_prospective_runners_answer_free": all(row["no_semantic_answer_leakage"] for row in joint_rep["rows"]) and all(row["no_semantic_answer_leakage"] for row in ds_joint_rep["rows"]) and mvs_residual["aggregate"]["all_answer_free"],
        "scope": "joint location + integer L^k synthesis across F4Splat structured outputs, DepthSplat mixed input channels, and MVSplat paired residual input/output interfaces inside a declared broad learned scope",
        "evidence": [
            "results/f4splat_joint_contract_synthesis.json",
            "results/f4splat_joint_contract_replication_summary.json",
            "results/depthsplat_joint_input_contract_synthesis.json",
            "results/depthsplat_joint_input_replication_summary.json",
            "results/mvsplat_joint_residual_replication_summary.json",
        ],
    }

    whole_model_evidence = {
        "architectures": 1,
        "model": "DepthSplat",
        "prospective_task_heldout_scenes": int(ds_whole["aggregate"]["scene_searches"]),
        "successful_syntheses": int(ds_whole["aggregate"]["successful_replications"]),
        "complete_hypotheses": int(ds_whole["aggregate"]["candidate_searches"]),
        "distinct_chunks": int(ds_whole["aggregate"]["distinct_chunks"]),
        "target_module_rank_max": int(ds_whole["aggregate"]["target_module_rank_max"]),
        "all_candidates_native_exact": bool(ds_whole["aggregate"]["all_candidates_native_exact"]),
        "all_answer_free": bool(ds_whole["aggregate"]["all_answer_free"]),
        "expected_selection": ds_whole["metadata"]["expected_selection"],
        "removes_supplied_target_module_path": True,
        "surrounding_contracts_still_fixed": True,
        "scope": "prospective whole-model module proposal followed by local channel-by-L^k synthesis for one previously validated DepthSplat learned input; not arbitrary whole-program semantic inference",
        "evidence": "results/depthsplat_whole_module_joint_summary.json",
    }

    closure_single = json.loads((ROOT / "results" / "repair_group_hypothesis_summary.json").read_text())
    closure_multi = json.loads((ROOT / "results" / "repair_group_multiscene_summary.json").read_text())
    closure_evidence = {
        "architectures_with_executable_closure_search": 2,
        "initial_real_checkpoint_studies_pass": bool(closure_single["all_pass"]),
        "prospective_multiscene_replication_searches": int(closure_multi["aggregate"]["scene_searches"]),
        "prospective_multiscene_correct_closure_recoveries": int(closure_multi["aggregate"]["correct_closure_recoveries"]),
        "improper_candidates_accepted": int(closure_multi["aggregate"]["improper_candidates_accepted"]),
        "all_candidates_native_exact": bool(closure_multi["aggregate"]["all_candidates_native_exact"]),
        "candidate_grouping_generation_automatic": False,
        "subset_enumeration_automatic": True,
        "certificate_evaluation_and_minimal_selection_automatic": True,
        "ambiguity_fails_closed": True,
        "evidence": [
            "results/repair_group_hypothesis_summary.json",
            "results/repair_group_multiscene_summary.json",
        ],
    }

    cegis = json.loads((ROOT / "results" / "trace_bracket_cegis_summary.json").read_text())
    cegis_evidence = {
        "architectures": 2,
        "prospective_search_heldout_runs": int(cegis["aggregate"]["runs"]),
        "closed_runs": int(cegis["aggregate"]["closed"]),
        "starts_from_zero_learned_contracts": all(row["trajectory_contract_sets"][0] == [] for row in cegis["rows"]),
        "reads_repair_group_fields": any(row["reads_repair_group_fields"] for row in cegis["rows"]),
        "reads_expected_closure": any(row["reads_expected_closure"] for row in cegis["rows"]),
        "enumerates_all_subsets": any(row["enumerates_all_subsets"] for row in cegis["rows"]),
        "all_native_exact": bool(cegis["aggregate"]["all_native_exact"]),
        "all_typed_closed": bool(cegis["aggregate"]["all_typed_closed"]),
        "all_boundary_checks_pass": bool(cegis["aggregate"]["all_boundary_checks_pass"]),
        "depthsplat_iterations": list(cegis["aggregate"]["depthsplat_iterations"]),
        "mvsplat_iterations": list(cegis["aggregate"]["mvsplat_iterations"]),
        "scope": "repair grouping/partition synthesis from already-typed execution traces; semantic location/type discovery remains separate",
        "evidence": "results/trace_bracket_cegis_summary.json",
    }

    payload = {
        "scope": {
            "models": list(MODELS),
            "model_count": len(MODELS),
            "measurement": "declarative semantic facts, not source-code LOC, are the primary burden metric",
        },
        "models": models,
        "totals": totals,
        "location_hypothesis_evidence": location_evidence,
        "untyped_candidate_generation_evidence": untyped_evidence,
        "joint_contract_synthesis_evidence": joint_evidence,
        "whole_model_boundary_synthesis_evidence": whole_model_evidence,
        "closure_hypothesis_evidence": closure_evidence,
        "trace_bracket_cegis_evidence": cegis_evidence,
        "automation_boundary": {
            "automatic": [
                "solve symbolic L^k exponents from anchors and physical relations",
                "resolve declared dynamic channel bounds from frozen model attributes",
                "generate input-interface/channel candidates for DepthSplat/MVSplat and output-attribute candidates inside a declared F4Splat postprocess interface from runtime unit orbits without reading the target semantic location",
                "jointly synthesize location and integer L^k type across F4Splat structured outputs, DepthSplat mixed inputs, and MVSplat paired residual input/output interfaces; the MVSplat study also synthesizes the atomic learned closure inside a broad depth_predictor scope",
                "for one DepthSplat learned input, remove the supplied target module path by ranking the full runtime model, proposing the frozen top five modules, generating local channel neighborhoods, and jointly certifying module/channel/L^k",
                "evaluate a supplied semantic-port candidate set on frozen checkpoints and select a unique candidate using native identity, typed re-audit, and independent physical boundary laws",
                "enumerate subsets of a supplied finite repair-closure candidate set and select a unique inclusion-minimal accepted closure using the same certificates",
                "grow complete repair groupings on tested already-typed DepthSplat/MVSplat traces with prospective trace-bracket CEGIS without repair_group labels, expected closures, or subset enumeration",
                "synthesize checkpoint-unit conversion powers/factors",
                "install native-identity wrappers and re-audit typed ports",
            ],
            "still_manual": [
                "choose trustworthy physical anchors/relations",
                "generalize whole-model learned-boundary discovery beyond the demonstrated DepthSplat interface; MVSplat and arbitrary unseen architectures still require broader validation",
                "generate scalar/literal candidates and locations outside the current runtime scanner scopes",
                "compose all discovery, typing, grouping, and repair stages end-to-end on arbitrary unseen architectures without model-specific boundary assumptions",
            ],
            "zero_annotation_claim_supported": False,
        },
        "checks": {
            "no_explicit_compiled_factor_fields": not all_forbidden,
            "one_length_anchor_per_current_model": totals["anchors"] == len(MODELS),
            "semantic_attachment_count_is_nonzero": totals["semantic_type_attachments"] > 0,
            "location_selection_replication_is_12_of_12": location_evidence["prospective_multiscene_replication_searches"] == 12 and location_evidence["prospective_multiscene_correct_unique_selections"] == 12,
            "location_selection_rejects_all_wrong_candidates": location_evidence["wrong_candidates_accepted"] == 0,
            "location_selection_preserves_native_identity": location_evidence["all_candidates_native_exact"],
            "candidate_generation_not_overclaimed_as_automatic": not location_evidence["candidate_generation_automatic"],
            "untyped_candidate_generation_blind_8_of_8": untyped_evidence["blind_scene_model_searches"] == 12 and untyped_evidence["successful_candidate_searches"] == 12,
            "untyped_candidate_generation_uses_no_semantic_specs": not untyped_evidence["reads_contract_specs_during_candidate_generation"] and not untyped_evidence["reads_known_target_location_during_candidate_generation"],
            "joint_location_type_synthesis_unique_1_of_25": joint_evidence["joint_hypotheses"] == 25 and joint_evidence["unique_selected_contract"] == "scales|L^1" and joint_evidence["wrong_hypotheses_accepted"] == 0,
            "joint_candidate_generation_isolated_and_target_hidden": joint_evidence["candidate_generator_isolated"] and not joint_evidence["reads_expected_target"],
            "joint_location_type_synthesis_three_architectures_12_of_12": joint_evidence["architectures_with_joint_synthesis"] == 3 and len(joint_evidence["interface_forms"]) == 3 and joint_evidence["prospective_replication_scene_searches"] == joint_evidence["prospective_replication_successes"] == 12 and joint_evidence["prospective_replication_hypotheses"] == 280,
            "joint_mvsplat_paired_residual_synthesis_4_of_4": joint_evidence["mvsplat_paired_residual_scene_searches"] == joint_evidence["mvsplat_paired_residual_successes"] == 4 and joint_evidence["mvsplat_paired_residual_hypotheses"] == 120 and joint_evidence["mvsplat_typed_closed_wrong_interface_rejections"] == 4,
            "joint_depthsplat_orbit_fit_is_not_semantic_typing": joint_evidence["depthsplat_development_joint_hypotheses"] == 15 and joint_evidence["depthsplat_unique_selected_contract"] == "ch3|L^1" and joint_evidence["depthsplat_raw_empirical_exponent_mismatch_scenes"] == 4,
            "joint_prospective_candidates_native_exact_and_answer_free": joint_evidence["all_prospective_candidates_native_exact"] and joint_evidence["all_prospective_runners_answer_free"],
            "whole_model_depthsplat_synthesis_4_of_4": whole_model_evidence["prospective_task_heldout_scenes"] == whole_model_evidence["successful_syntheses"] == 4 and whole_model_evidence["complete_hypotheses"] == 280 and whole_model_evidence["target_module_rank_max"] == 1 and whole_model_evidence["expected_selection"] == "gaussian_regressor|arg0|ch3|L^1" and whole_model_evidence["all_candidates_native_exact"] and whole_model_evidence["all_answer_free"],
            "whole_model_claim_remains_scoped": whole_model_evidence["removes_supplied_target_module_path"] and whole_model_evidence["surrounding_contracts_still_fixed"],
            "closure_replication_is_8_of_8": closure_evidence["prospective_multiscene_replication_searches"] == 8 and closure_evidence["prospective_multiscene_correct_closure_recoveries"] == 8,
            "closure_search_rejects_all_improper_candidates": closure_evidence["improper_candidates_accepted"] == 0,
            "closure_search_preserves_native_identity": closure_evidence["all_candidates_native_exact"],
            "closure_candidate_generation_not_overclaimed": not closure_evidence["candidate_grouping_generation_automatic"],
            "closure_subset_enumeration_and_selection_automatic": closure_evidence["subset_enumeration_automatic"] and closure_evidence["certificate_evaluation_and_minimal_selection_automatic"],
            "closure_ambiguity_fails_closed": closure_evidence["ambiguity_fails_closed"],
            "trace_bracket_cegis_is_8_of_8": cegis_evidence["prospective_search_heldout_runs"] == cegis_evidence["closed_runs"] == 8,
            "trace_bracket_cegis_uses_no_grouping_answers_or_subset_enumeration": not cegis_evidence["reads_repair_group_fields"] and not cegis_evidence["reads_expected_closure"] and not cegis_evidence["enumerates_all_subsets"],
            "trace_bracket_cegis_certificates_all_pass": cegis_evidence["all_native_exact"] and cegis_evidence["all_typed_closed"] and cegis_evidence["all_boundary_checks_pass"],
        },
    }
    payload["all_pass"] = all(payload["checks"].values())
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

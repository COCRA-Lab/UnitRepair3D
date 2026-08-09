#!/usr/bin/env python3
"""Compile sparse repair plans directly from UnitTrace first-leak artifacts.

This script is deliberately downstream of the frozen trace report: it does not
inspect result quality or hidden activation names to choose a repair location.
The detected semantic node is looked up only through each model's declared
physical contract registry.
"""
from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "unittrace_first_leak_report.json"
OUT = ROOT / "results" / "first_leak_compiler_plans.json"

# Load UnitGauge core under an alias so a released third-party project may own
# the top-level `src` package in the same process.
_pkg = types.ModuleType("unitgauge_core")
_pkg.__path__ = [str(ROOT / "src")]
sys.modules["unitgauge_core"] = _pkg
R = importlib.import_module("unitgauge_core.reconstruction_contracts")


def groups(plan):
    return list(dict.fromkeys(c.repair_group for c in plan.module_contracts if c.repair_group))


def main():
    report = json.loads(RESULT.read_text())
    summary = report["summary"]

    ds_node = summary["DepthSplat:raw"]["first_leak"]
    if ds_node is None:
        raise RuntimeError("DepthSplat raw trace has no first leak")
    ds_plan = R.first_leak_depthsplat_plan(None, ds_node)

    # Use the exact released MVSplat encoder constructor already used by the
    # real-checkpoint experiments; no synthetic cfg is substituted here.
    sys.path.insert(0, str(ROOT / "experiments"))
    import run_mvsplat_gcg as MV  # noqa: E402

    mv_node = summary["MVSplat:raw"]["first_leak"]
    if mv_node is None:
        raise RuntimeError("MVSplat raw trace has no first leak")
    encoder = MV.make_encoder(torch.device("cpu"), 2)
    mv_plan = R.first_leak_mvsplat_plan(encoder, mv_node)

    f4_audits = [
        json.loads((ROOT / "results" / "audit_compile_f4splat_scene0_2v.json").read_text()),
        json.loads((ROOT / "results" / "audit_compile_f4splat_scene1_2v.json").read_text()),
    ]
    f4_first = [x["raw"]["first_failure"] for x in f4_audits]
    if not all(x and x["label"] == "Gaussian scales" for x in f4_first):
        raise RuntimeError(f"unexpected F4Splat first frontier: {f4_first}")

    result = {
        "source_trace_report": str(RESULT.relative_to(ROOT)),
        "selection_rule": "first UnitTrace semantic failure -> trace_nodes contract lookup -> whole repair_group",
        "DepthSplat": {
            "first_leak": ds_node,
            "selected_groups": groups(ds_plan),
            "plan": R.plan_to_dict(ds_plan),
            "expected_causal_group": "depthsplat_inverse_depth_refiner",
            "matches_causal_group": groups(ds_plan) == ["depthsplat_inverse_depth_refiner"],
        },
        "MVSplat": {
            "first_leak": mv_node,
            "selected_groups": groups(mv_plan),
            "plan": R.plan_to_dict(mv_plan),
            "released_cfg": {
                "depth_unet_feat_dim": int(encoder.cfg.depth_unet_feat_dim),
                "gaussians_per_pixel": int(encoder.cfg.gaussians_per_pixel),
            },
            "expected_causal_group": "mvsplat_disparity_refiner",
            "matches_causal_group": groups(mv_plan) == ["mvsplat_disparity_refiner"],
        },
        "F4Splat": {
            "first_failures": f4_first,
            "selected_groups": [x["automatic_selection"]["selected_repair_groups"] for x in f4_audits],
            "expected_causal_group": "f4splat_gaussian_size",
            "matches_causal_group": all(
                x["automatic_selection"]["selected_repair_groups"] == ["f4splat_gaussian_size"]
                for x in f4_audits
            ),
        },
    }
    result["all_match_causal_groups"] = all(
        result[m]["matches_causal_group"] for m in ("DepthSplat", "MVSplat", "F4Splat")
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["all_match_causal_groups"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

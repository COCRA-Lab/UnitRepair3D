#!/usr/bin/env python3
"""Combine fixed-21 four-scale evidence across five released checkpoint instances."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "multicheckpoint_unit_evidence_summary.json"


def main():
    base = json.loads((R / "crossscale_21scene_summary.json").read_text())
    re10k = json.loads((R / "re10k_checkpoint_dl3dv_21scene_summary.json").read_text())
    checkpoint_rows = {
        "DepthSplat-DL3DV": base["models"]["DepthSplat"],
        "MVSplat-DL3DV": base["models"]["MVSplat"],
        "F4Splat-RE10K": base["models"]["F4Splat"],
        "DepthSplat-RE10K": re10k["models"]["DepthSplat-RE10K"],
        "MVSplat-RE10K": re10k["models"]["MVSplat-RE10K"],
    }
    cases = sum(int(x["cases"]) for x in checkpoint_rows.values())
    raw = sum(int(x.get("raw_failures", x.get("raw_rgb_failures"))) for x in checkpoint_rows.values())
    repaired = sum(int(x.get("compiled_successes", x.get("compiled_rgb_successes"))) for x in checkpoint_rows.values())
    result = {
        "metadata": {
            "architectures": 3,
            "released_checkpoint_instances": 5,
            "physical_scenes": 21,
            "unit_scales_per_checkpoint": 4,
            "counting_unit": "model-checkpoint x physical-scene x passive-unit-scale evaluation",
            "important_nonindependence_note": "420 evaluations are not 420 independent physical scenes; the same frozen 21-scene manifest is reused across checkpoint instances and scales",
        },
        "checkpoint_instances": checkpoint_rows,
        "aggregate": {
            "cases": cases,
            "raw_rgb_failures": raw,
            "compiled_rgb_successes": repaired,
            "all_raw_fail": raw == cases,
            "all_compiled_pass": repaired == cases,
        },
        "source_summaries": [
            "results/crossscale_21scene_summary.json",
            "results/re10k_checkpoint_dl3dv_21scene_summary.json",
        ],
    }
    if cases != 420:
        raise RuntimeError(f"expected 420 preregistered/model-checkpoint evaluations, got {cases}")
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

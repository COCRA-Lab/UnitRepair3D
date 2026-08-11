#!/usr/bin/env python3
"""Source-backed ecosystem inventory of physical numerical conventions.

The six repositories are the pre-existing UnitRepair3D audit scope; they are not
selected based on this scan. This audit proves only that a pinned codebase
contains an explicit numerical world-scale convention or dimensionful boundary
constant. It does *not* turn a source convention into a runtime bug claim.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "physical_convention_ecosystem_inventory.json"

EXPECTED_COMMITS = {
    "DepthSplat": "2dad25a7b9ba7c5537aba08463ef88d8511a06be",
    "MVSplat": "01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01",
    "F4Splat": "127ed096c1ab7c4aa65431dc659bc08592adbb22",
    "TokenGS": "b16269c500a8894cda342bc9cf406e31169541e3",
    "Instant-NuRec": "1ce2288e646548e61fea6100bc58de3acd4bc8d0",
    "PF3Plat": "ec4d1b294a3b9d54ed2123019214eed736858660",
}

ENTRIES = {
    "DepthSplat": {
        "repo": "third_party/depthsplat",
        "category": "dimensionful model/geometric constants",
        "anchors": [
            ("config/model/encoder/depthsplat.yaml", "gaussian_scale_max: 3."),
            ("src/model/encoder/unimatch/matching.py", "clamp_min_depth=1e-3"),
            ("config/experiment/dl3dv.yaml", "near: 0.5"),
            ("config/experiment/dl3dv.yaml", "far: 200."),
        ],
        "interpretation": "released checkpoint path contains fixed numerical length-scale bounds/literals",
        "dynamic_evidence": "released-checkpoint UnitTrace/UnitRepair on DL3DV/ACID and multi-checkpoint protocols",
        "dynamic": True,
    },
    "MVSplat": {
        "repo": "third_party/mvsplat",
        "category": "preprocessor/checkpoint convention override",
        "anchors": [
            ("config/dataset/re10k.yaml", "make_baseline_1: true"),
            ("config/dataset/re10k.yaml", "baseline_scale_bounds: true"),
            ("config/experiment/re10k.yaml", "make_baseline_1: false"),
            ("config/experiment/re10k.yaml", "baseline_scale_bounds: false"),
        ],
        "interpretation": "repository dataset default and released RE10K experiment intentionally use different world-scale preprocessing conventions",
        "dynamic_evidence": "two-sequence frozen natural configuration-compatibility study plus broader UnitRepair protocols",
        "dynamic": True,
    },
    "F4Splat": {
        "repo": "third_party/f4splat",
        "category": "absolute learned-output scale literal",
        "anchors": [
            ("src/model/encoder/encoder_f4splat.py", "gs_scales = 0.001 * F.softplus(gs_scales)"),
        ],
        "interpretation": "Gaussian size head contains an absolute numerical world-size multiplier",
        "dynamic_evidence": "released-checkpoint predicted-world gauge repair and automatic output-candidate studies",
        "dynamic": True,
    },
    "TokenGS": {
        "repo": "third_party/tokengs",
        "category": "multiple camera/world canonicalization modes",
        "anchors": [
            ("tokengs/options.py", "camera_scale_method: Literal[\"constant\", \"distance\", \"bound\", \"pointmap\"] = \"constant\""),
            ("tokengs/data/provider.py", "final_scene_scale = self.scene_scale/dist"),
            ("tokengs/data/provider.py", "final_scene_scale = self.scene_scale / avg_dist"),
        ],
        "interpretation": "one released codebase exposes several mutually different scene-scale conventions",
        "dynamic_evidence": "21-scene boundary control: distance canonicalization closes orbit but materially changes the released native mapping",
        "dynamic": True,
    },
    "Instant-NuRec": {
        "repo": "third_party/instant_nurec",
        "category": "explicit sensor-to-checkpoint scene carrier",
        "anchors": [
            ("instant_nurec/config_schema/models.py", "scene_rescale: float = Field(default=0.15, description=\"Rescale scenes for model input and output\")"),
            ("instant_nurec/model/inference.py", "c2w[:, :3, 3] *= self.scene_rescale"),
            ("instant_nurec/model/backbone/decoders.py", "- math.log(scene_rescale)"),
            ("instant_nurec/model/backbone/decoders.py", "context_prev_flow = context_prev_flow / scene_rescale"),
        ],
        "interpretation": "released driving inference explicitly links physical camera translations and predicted physical outputs through one checkpoint-scale carrier",
        "dynamic_evidence": "strict-load PA-front checkpoint positive control with generic L^-1 scalar carrier compilation",
        "dynamic": True,
    },
    "PF3Plat": {
        "repo": "third_party/pf3plat",
        "category": "preprocessor/checkpoint convention override",
        "anchors": [
            ("config/dataset/re10k.yaml", "make_baseline_1: true"),
            ("config/dataset/re10k.yaml", "baseline_scale_bounds: true"),
            ("config/experiment/re10k.yaml", "make_baseline_1: false"),
            ("config/experiment/re10k.yaml", "baseline_scale_bounds: false"),
        ],
        "interpretation": "repository dataset default and experiment config expose different world-scale preprocessing conventions",
        "dynamic_evidence": "none in UnitRepair3D: no local released PF3Plat checkpoint; static audit only",
        "dynamic": False,
    },
}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def occurrences(text: str, needle: str) -> list[int]:
    return [i for i, line in enumerate(text.splitlines(), start=1) if needle in line]


def main() -> None:
    models = {}
    all_source = True
    commits = True
    for model, cfg in ENTRIES.items():
        repo = ROOT / cfg["repo"]
        head = git_head(repo)
        commit_ok = head == EXPECTED_COMMITS[model]
        commits = commits and commit_ok
        anchors = []
        for rel, needle in cfg["anchors"]:
            path = repo / rel
            text = path.read_text(errors="replace")
            lines = occurrences(text, needle)
            ok = bool(lines)
            all_source = all_source and ok
            anchors.append({
                "path": str(path.relative_to(ROOT)),
                "sha256": file_sha(path),
                "required_snippet": needle,
                "matching_lines": lines,
                "present": ok,
            })
        models[model] = {
            "repo": cfg["repo"],
            "expected_commit": EXPECTED_COMMITS[model],
            "observed_commit": head,
            "commit_matches": commit_ok,
            "category": cfg["category"],
            "source_anchors": anchors,
            "all_source_anchors_present": all(x["present"] for x in anchors),
            "interpretation": cfg["interpretation"],
            "dynamic_evidence_available": bool(cfg["dynamic"]),
            "dynamic_evidence": cfg["dynamic_evidence"],
        }

    dynamic = sum(int(x["dynamic_evidence_available"]) for x in models.values())
    payload = {
        "metadata": {
            "scope": "the six pre-existing pinned UnitRepair3D audit repositories",
            "selection_policy": "fixed before this ecosystem inventory; no repository was added or removed based on convention-scan outcome",
            "claim_boundary": "source anchors establish explicit numerical world-scale conventions, not runtime failure prevalence or upstream bugs",
        },
        "models": models,
        "aggregate": {
            "repositories": len(models),
            "repositories_with_source_convention_anchor": sum(int(x["all_source_anchors_present"]) for x in models.values()),
            "repositories_with_dynamic_unit_evidence_in_current_project": dynamic,
            "static_only_repositories": [k for k, v in models.items() if not v["dynamic_evidence_available"]],
            "all_pinned_commits_match": commits,
            "all_required_source_anchors_present": all_source,
        },
    }
    payload["all_pass"] = (
        payload["aggregate"]["repositories"] == 6
        and payload["aggregate"]["repositories_with_source_convention_anchor"] == 6
        and dynamic == 5
        and payload["aggregate"]["static_only_repositories"] == ["PF3Plat"]
        and commits and all_source
    )
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

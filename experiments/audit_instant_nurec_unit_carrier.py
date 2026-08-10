#!/usr/bin/env python3
"""Static certificate for Instant-NuRec's released ``scene_rescale`` carrier.

This does not claim dynamic equivariance.  It freezes source/checkpoint provenance
and machine-checks the three source-level uses that motivate the prospectively
registered L^-1 carrier hypothesis.  The separate dynamic runner must still pass.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "instant_nurec_unit_carrier_prereg.json"
UP = ROOT / "third_party" / "instant_nurec"
OUT = ROOT / "results" / "instant_nurec_unit_carrier_static_audit.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def require_text(path: Path, needle: str) -> dict:
    text = path.read_text()
    return {
        "file": str(path.relative_to(ROOT)),
        "needle": needle,
        "count": text.count(needle),
        "present": needle in text,
        "sha256": sha256(path),
    }


def main() -> None:
    pre = json.loads(PREREG.read_text())
    checkpoint = ROOT / pre["upstream"]["checkpoint"]
    source_commit = git_head(UP)

    checks = {
        "camera_translation_times_carrier": require_text(
            UP / "instant_nurec" / "model" / "inference.py",
            "c2w[:, :3, 3] *= self.scene_rescale",
        ),
        "depth_divides_carrier": require_text(
            UP / "instant_nurec" / "model" / "static_core.py",
            "pred_depth = torch.exp(depth_and_dconf[:, :, 0].unsqueeze(-1) - math.log(scene_rescale))",
        ),
        "gaussian_scale_divides_carrier": require_text(
            UP / "instant_nurec" / "model" / "activations.py",
            "scale = scale / scene_rescale",
        ),
        "camera_encoder_uses_translation_directly": require_text(
            UP / "instant_nurec" / "model" / "blocks" / "dav3.py",
            "translation = T_camera_world[..., :3, 3].float()",
        ),
    }

    result = {
        "preregistration": str(PREREG.relative_to(ROOT)),
        "preregistration_sha256": sha256(PREREG),
        "upstream_commit_expected": pre["upstream"]["git_commit"],
        "upstream_commit_observed": source_commit,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_bytes_expected": pre["upstream"]["checkpoint_bytes"],
        "checkpoint_bytes_observed": checkpoint.stat().st_size,
        "checkpoint_sha256_expected": pre["upstream"]["checkpoint_sha256"],
        "checkpoint_sha256_observed": sha256(checkpoint),
        "carrier_semantic_exponent": -1,
        "source_checks": checks,
        "interpretation": (
            "Static source evidence is consistent with scene_rescale as an inverse-length checkpoint carrier: "
            "camera translation enters learned camera tokens after multiplication by the carrier, while predicted "
            "depth and Gaussian scale divide by it. Dynamic released-checkpoint inference is still required."
        ),
    }
    result["all_pass"] = (
        result["upstream_commit_observed"] == result["upstream_commit_expected"]
        and result["checkpoint_bytes_observed"] == result["checkpoint_bytes_expected"]
        and result["checkpoint_sha256_observed"] == result["checkpoint_sha256_expected"]
        and all(v["present"] for v in checks.values())
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)
    print(f"RESULT_JSON={OUT}")


if __name__ == "__main__":
    main()

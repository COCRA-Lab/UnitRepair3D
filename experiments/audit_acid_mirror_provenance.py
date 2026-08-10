#!/usr/bin/env python3
"""Audit one ACID mirror chunk against upstream-released PixelSplat-style indices.

This certificate is deliberately provenance-limited: it establishes exact mirror
object identity, safe torch schema compatibility, upstream evaluation-index key
agreement, and camera parse sanity.  It does *not* relabel a third-party mirror
as an official dataset host.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CHUNK = ROOT / "external_data" / "acid_mirror_probe" / "test" / "000000.torch"
OUT = ROOT / "results" / "acid_mirror_format_provenance.json"
EXPECTED_BYTES = 109_912_617
EXPECTED_SHA256 = "6e2f7142fe245ecd006c8c4229d700bccd7ea5c05e5b6f605a369779efb9c443"
MIRROR_REPO = "Sensen02/ACID_PixelSplat"
MIRROR_COMMIT = "84ad34770f43c4eda575a9e3ccd9c1fdda461143"
INDEX_PATHS = (
    ROOT / "third_party" / "mvsplat" / "assets" / "evaluation_index_acid.json",
    ROOT / "third_party" / "pf3plat" / "assets" / "evaluation_index_acid.json",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_poses(poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b = poses.shape[0]
    K = torch.eye(3, dtype=torch.float32).repeat(b, 1, 1)
    K[:, 0, 0] = poses[:, 0]
    K[:, 1, 1] = poses[:, 1]
    K[:, 0, 2] = poses[:, 2]
    K[:, 1, 2] = poses[:, 3]
    w2c = torch.eye(4, dtype=torch.float32).repeat(b, 1, 1)
    w2c[:, :3] = poses[:, 6:].reshape(b, 3, 4)
    return torch.linalg.inv(w2c), K


def main() -> None:
    if CHUNK.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError("ACID probe byte count changed")
    observed_sha = sha256(CHUNK)
    if observed_sha != EXPECTED_SHA256:
        raise RuntimeError("ACID probe content hash changed")

    rows = torch.load(CHUNK, map_location="cpu", weights_only=True)
    if not isinstance(rows, list) or not rows:
        raise TypeError("expected non-empty list payload")
    expected_keys = {"url", "timestamps", "cameras", "images", "key"}

    index_payloads = [json.loads(path.read_text()) for path in INDEX_PATHS]
    index_hashes = [sha256(path) for path in INDEX_PATHS]
    keys = []
    scene_rows = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != expected_keys:
            raise TypeError(f"unexpected ACID row schema: {type(row)!r} {set(row) if isinstance(row, dict) else None}")
        key = str(row["key"])
        keys.append(key)
        cameras = row["cameras"]
        images = row["images"]
        timestamps = row["timestamps"]
        if not torch.is_tensor(cameras) or cameras.ndim != 2 or cameras.shape[1] != 18:
            raise ValueError(f"{key}: cameras must be [N,18]")
        if not isinstance(images, list) or len(images) != cameras.shape[0]:
            raise ValueError(f"{key}: image count mismatch")
        if not torch.is_tensor(timestamps) or len(timestamps) != cameras.shape[0]:
            raise ValueError(f"{key}: timestamp count mismatch")
        if not all(torch.is_tensor(x) and x.dtype == torch.uint8 and x.ndim == 1 for x in images):
            raise TypeError(f"{key}: encoded images are not uint8 byte tensors")

        c2w, K = convert_poses(cameras.float())
        det = torch.linalg.det(c2w[:, :3, :3])
        parse_ok = bool(
            torch.isfinite(c2w).all()
            and torch.isfinite(K).all()
            and torch.all((det > 0.999) & (det < 1.001))
        )
        memberships = [key in index for index in index_payloads]
        eval_entries = [index.get(key) for index in index_payloads]
        scene_rows.append({
            "key": key,
            "frames": int(cameras.shape[0]),
            "camera_shape": list(cameras.shape),
            "parse_ok": parse_ok,
            "rotation_det_min": float(det.min()),
            "rotation_det_max": float(det.max()),
            "camera_center_norm_min": float(c2w[:, :3, 3].norm(dim=-1).min()),
            "camera_center_norm_max": float(c2w[:, :3, 3].norm(dim=-1).max()),
            "present_in_all_upstream_indices": all(memberships),
            "evaluation_entry": eval_entries[0],
            "evaluation_entries_identical": all(x == eval_entries[0] for x in eval_entries[1:]),
        })

    result = {
        "mirror": {
            "repository": MIRROR_REPO,
            "repository_commit": MIRROR_COMMIT,
            "hosting_status": "third-party public mirror; not relabeled as official",
            "probe_path": str(CHUNK.relative_to(ROOT)),
            "probe_bytes": CHUNK.stat().st_size,
            "probe_sha256": observed_sha,
            "safe_load": "torch.load(weights_only=True)",
        },
        "schema": {
            "payload_type": "list",
            "scene_count": len(rows),
            "row_keys": sorted(expected_keys),
            "scene_keys": keys,
        },
        "upstream_evaluation_indices": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": digest,
                "entries": len(payload),
            }
            for path, digest, payload in zip(INDEX_PATHS, index_hashes, index_payloads, strict=True)
        ],
        "upstream_indices_byte_identical": index_hashes[0] == index_hashes[1],
        "scenes": scene_rows,
        "checks": {
            "exact_mirror_object": observed_sha == EXPECTED_SHA256 and CHUNK.stat().st_size == EXPECTED_BYTES,
            "safe_schema_load": len(rows) == 5 and len(set(keys)) == 5,
            "all_scene_keys_in_both_upstream_indices": all(x["present_in_all_upstream_indices"] for x in scene_rows),
            "evaluation_entries_agree_across_upstream_repos": all(x["evaluation_entries_identical"] for x in scene_rows),
            "camera_parser_sane": all(x["parse_ok"] for x in scene_rows),
            "upstream_indices_byte_identical": index_hashes[0] == index_hashes[1],
        },
        "claim_boundary": (
            "This certificate supports format/split compatibility with the upstream-released ACID evaluation assets. "
            "It does not prove that the third-party mirror is the original official host or grant a stronger provenance claim."
        ),
    }
    result["all_pass"] = all(result["checks"].values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

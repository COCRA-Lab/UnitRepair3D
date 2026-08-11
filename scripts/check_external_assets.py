#!/usr/bin/env python3
"""Verify UnitRepair3D external source, checkpoint, and dataset pins.

This script uses only the Python standard library. It never downloads files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reproducibility" / "assets.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_repo(row: dict) -> dict:
    path = ROOT / row["path"]
    out = {"kind": "repo", "name": row["name"], "path": row["path"], "expected_commit": row["commit"]}
    if not (path / ".git").exists():
        return {**out, "pass": False, "reason": "missing git checkout"}
    try:
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception as exc:
        return {**out, "pass": False, "reason": f"git rev-parse failed: {exc}"}
    return {**out, "observed_commit": head, "pass": head == row["commit"]}


def check_checkpoint(row: dict) -> dict:
    path = ROOT / row["path"]
    out = {
        "kind": "checkpoint",
        "name": row["name"],
        "path": row["path"],
        "expected_bytes": row["bytes"],
        "expected_sha256": row["sha256"],
    }
    if not path.is_file():
        return {**out, "pass": False, "reason": "missing file"}
    size = path.stat().st_size
    digest = sha256(path) if size == row["bytes"] else None
    return {
        **out,
        "observed_bytes": size,
        "observed_sha256": digest,
        "pass": size == row["bytes"] and digest == row["sha256"],
    }


def check_dataset(row: dict) -> dict:
    root = ROOT / row["local_root"]
    manifest_path = ROOT / row["manifest"]
    out = {
        "kind": "dataset",
        "name": row["name"],
        "root": row["local_root"],
        "manifest": row["manifest"],
    }
    if not manifest_path.is_file():
        return {**out, "pass": False, "reason": "missing committed manifest"}
    if not root.is_dir():
        return {**out, "pass": False, "reason": "missing dataset root"}
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["chunks"]
    problems = []
    checked = 0
    for chunk in rows:
        p = root / chunk["file"]
        if not p.is_file():
            problems.append({"file": chunk["file"], "reason": "missing"})
            continue
        size = p.stat().st_size
        if size != int(chunk["bytes"]):
            problems.append({"file": chunk["file"], "reason": "byte-count mismatch", "observed": size, "expected": chunk["bytes"]})
            continue
        digest = sha256(p)
        expected = chunk[row["chunk_hash_field"]]
        if digest != expected:
            problems.append({"file": chunk["file"], "reason": "sha256 mismatch", "observed": digest, "expected": expected})
            continue
        checked += 1
    cardinality_ok = len(rows) == int(row["expected_chunks"])
    return {
        **out,
        "manifest_chunks": len(rows),
        "expected_chunks": row["expected_chunks"],
        "verified_chunks": checked,
        "problems": problems,
        "pass": cardinality_ok and checked == len(rows) and not problems,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", action="store_true", help="check third-party Git revisions")
    ap.add_argument("--checkpoints", action="store_true", help="check released checkpoint sizes and SHA256 values")
    ap.add_argument("--datasets", action="store_true", help="check every frozen dataset chunk against its manifest")
    ap.add_argument("--all", action="store_true", help="run all checks")
    args = ap.parse_args()
    if not (args.repos or args.checkpoints or args.datasets or args.all):
        ap.error("choose --repos, --checkpoints, --datasets, or --all")

    data = json.loads(ASSETS.read_text())
    checks = []
    if args.all or args.repos:
        checks.extend(check_repo(row) for row in data["third_party"])
    if args.all or args.checkpoints:
        checks.extend(check_checkpoint(row) for row in data["checkpoints"])
    if args.all or args.datasets:
        checks.extend(check_dataset(row) for row in data["datasets"])

    passed = sum(bool(row["pass"]) for row in checks)
    payload = {"passed": passed, "total": len(checks), "all_pass": passed == len(checks), "checks": checks}
    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if payload["all_pass"] else 1)


if __name__ == "__main__":
    main()

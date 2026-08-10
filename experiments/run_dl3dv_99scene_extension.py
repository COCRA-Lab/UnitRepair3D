#!/usr/bin/env python3
"""Resumable scheduler for the preregistered 99-scene DL3DV extension.

The scheduler never changes scientific thresholds. It verifies the frozen data
manifest, skips only structurally complete output files from the same manifest,
uses at most three GPUs, retries failed bundles once, and finally runs the strict
aggregate verifier.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "dl3dv_99scene_manifest.json"
PREREG = ROOT / "experiments" / "dl3dv_99scene_extension_prereg.json"
DATA = ROOT / "external_data" / "depthsplat" / "dl3dv_480p_test_large" / "test"
BASE = ROOT / "results" / "dl3dv_99scene"
LOGS = ROOT / ".aris" / "dl3dv99"
PY = ROOT / ".venv" / "bin" / "python"
EXPECTED_MANIFEST_SHA = "44ae2524c75a4ce0a2e7adfd4058d8ea973229f7b547309dbb191643940e7e26"
EXPECTED_PREREG_SHA = "ea00141ff12155adde4d016a432969e28501224a12ee9b208ad216d76cc35015"
ORIGINAL = {"000021.torch", "000041.torch", "000009.torch", "000043.torch", "000019.torch", "000002.torch", "000025.torch"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_protocol() -> tuple[dict, dict]:
    if sha256(MANIFEST) != EXPECTED_MANIFEST_SHA:
        raise RuntimeError("99-scene manifest changed after freeze")
    if sha256(PREREG) != EXPECTED_PREREG_SHA:
        raise RuntimeError("99-scene extension preregistration changed after freeze")
    manifest = json.loads(MANIFEST.read_text())
    prereg = json.loads(PREREG.read_text())
    if len(manifest["chunks"]) != 33 or int(manifest["expected_scenes"]) != 99:
        raise RuntimeError("frozen manifest cardinality mismatch")
    return manifest, prereg


def wait_for_data(manifest: dict) -> None:
    # Poll only cheap existence/size until the download/repair job finishes.
    while True:
        incomplete = []
        for x in manifest["chunks"]:
            p = DATA / x["file"]
            if not p.exists() or p.stat().st_size != int(x["bytes"]):
                incomplete.append(x["file"])
        if not incomplete:
            break
        print(json.dumps({"event": "data_wait", "remaining": len(incomplete), "sample": incomplete[:6]}), flush=True)
        time.sleep(30)

    # Hash every file exactly once before launching any new inference.
    bad = []
    for x in manifest["chunks"]:
        p = DATA / x["file"]
        got = sha256(p)
        if got != x["lfs_sha256"]:
            bad.append({"file": x["file"], "expected": x["lfs_sha256"], "observed": got})
    if bad:
        raise RuntimeError(f"dataset SHA verification failed: {bad}")
    print(json.dumps({"event": "data_verified", "chunks": 33, "scenes": 99}), flush=True)


def selected_gpus(n: int = 3) -> list[str]:
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in text.splitlines():
        idx, mem, util = [int(x.strip()) for x in line.split(",")]
        rows.append((mem, util, idx))
    rows.sort()
    return [str(idx) for _, _, idx in rows[:n]]


def expected_path(model: str, mode: str, chunk: str) -> Path:
    stem = chunk.removesuffix(".torch")
    if model == "depthsplat":
        return BASE / "depthsplat" / f"depthsplat_{mode}_{stem}.json"
    if model == "mvsplat":
        return BASE / "mvsplat" / f"mvsplat_{mode}_{stem}.json"
    if model == "f4splat":
        return BASE / "f4splat" / f"f4splat_compiled_{stem}.json"
    raise KeyError(model)


def structurally_complete(model: str, mode: str, chunk: str) -> bool:
    path = expected_path(model, mode, chunk)
    if not path.exists():
        return False
    try:
        x = json.loads(path.read_text())
        rows = x["rows"]
        if len(rows) != 3 or len({r["scene"] for r in rows}) != 3:
            return False
        if any(set(r.get("scales", r.get("raw", {}))) != {"0.5", "2.0"} for r in rows):
            return False
        meta = x["metadata"]
        if meta["chunk"] != chunk:
            return False
        manifest_key = "source_manifest" if model == "depthsplat" else "manifest"
        if meta[manifest_key] != "experiments/dl3dv_99scene_manifest.json":
            return False
        if model != "f4splat" and meta["mode"] != mode:
            return False
        return True
    except Exception:
        return False


def command(model: str, mode: str, chunk: str) -> list[str]:
    common = [
        "--chunk", chunk,
        "--scales", "0.5", "2.0",
        "--output-namespace", "dl3dv_99scene",
        "--manifest", "experiments/dl3dv_99scene_manifest.json",
        "--device", "cuda:0",
    ]
    if model == "depthsplat":
        return [str(PY), "experiments/depthsplat_prevalence_rgb_gcg.py", "--mode", mode, *common]
    if model == "mvsplat":
        return [str(PY), "experiments/mvsplat_21scene_unit_gcg.py", "--mode", mode, *common]
    if model == "f4splat":
        return [str(PY), "experiments/f4splat_21scene_unit_gcg.py", *common]
    raise KeyError(model)


def run_task(gpu: str, model: str, mode: str, chunk: str) -> dict:
    path = expected_path(model, mode, chunk)
    if structurally_complete(model, mode, chunk):
        return {"status": "skip", "gpu": gpu, "model": model, "mode": mode, "chunk": chunk, "path": str(path)}
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{model}_{mode}_{chunk.removesuffix('.torch')}.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = command(model, mode, chunk)
    for attempt in (1, 2):
        print(json.dumps({"event": "task_start", "gpu": gpu, "model": model, "mode": mode, "chunk": chunk, "attempt": attempt}), flush=True)
        with log.open("a") as f:
            f.write(f"\n=== attempt {attempt} ===\n{' '.join(cmd)}\n")
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode == 0 and structurally_complete(model, mode, chunk):
            return {"status": "ok", "gpu": gpu, "model": model, "mode": mode, "chunk": chunk, "attempt": attempt, "path": str(path)}
        print(json.dumps({"event": "task_retry", "gpu": gpu, "model": model, "mode": mode, "chunk": chunk, "attempt": attempt, "rc": proc.returncode}), flush=True)
        time.sleep(3)
    return {"status": "failed", "gpu": gpu, "model": model, "mode": mode, "chunk": chunk, "log": str(log)}


def worker(gpu: str, bundles: list[tuple[str, str, str]]) -> list[dict]:
    out = []
    for model, mode, chunk in bundles:
        row = run_task(gpu, model, mode, chunk)
        out.append(row)
        print(json.dumps({"event": "task_done", **row}), flush=True)
    return out


def main() -> None:
    manifest, _ = verify_protocol()
    wait_for_data(manifest)
    chunks = [x["file"] for x in manifest["chunks"]]
    # New scenes first, then rerun the original seven for a homogeneous 99-scene certificate.
    chunks.sort(key=lambda c: (c in ORIGINAL, c))
    tasks = []
    for chunk in chunks:
        tasks.extend([
            ("depthsplat", "raw", chunk),
            ("depthsplat", "compiled", chunk),
            ("mvsplat", "raw", chunk),
            ("mvsplat", "compiled", chunk),
            ("f4splat", "combined", chunk),
        ])
    gpus = selected_gpus(3)
    print(json.dumps({"event": "scheduler_start", "gpus": gpus, "tasks": len(tasks), "chunks": len(chunks)}), flush=True)
    buckets = [[] for _ in gpus]
    for i, task in enumerate(tasks):
        buckets[i % len(gpus)].append(task)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(worker, gpu, bucket) for gpu, bucket in zip(gpus, buckets, strict=True)]
        for fut in concurrent.futures.as_completed(futs):
            results.extend(fut.result())
    failed = [x for x in results if x["status"] == "failed"]
    print(json.dumps({"event": "scheduler_complete", "tasks": len(results), "failed": failed}), flush=True)
    if failed:
        raise SystemExit(1)
    subprocess.run([str(PY), "experiments/summarize_dl3dv_99scene.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

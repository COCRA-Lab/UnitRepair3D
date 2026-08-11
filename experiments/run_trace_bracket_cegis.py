#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
PROTOCOL = ROOT / "experiments" / "trace_bracket_cegis_protocol.json"
LOCKED_SHA = "d160677116a7838ff76b83107ac22d7cd845c880cba9ca734883f189443051be"
OUT = ROOT / "results" / "trace_bracket_cegis"
LOG = ROOT / ".aris" / "trace_bracket_cegis"
GPUS = list(range(8))


def valid(model: str, i: int, scene: str) -> bool:
    path = OUT / f"{model}_scene{i}.json"
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text())
    except Exception:
        return False
    m = d.get("metadata", {})
    return (
        m.get("protocol_sha256") == LOCKED_SHA
        and m.get("model") == model
        and m.get("scene") == scene
        and bool(d.get("closed"))
        and bool(d.get("trajectory", [{}])[-1].get("certificate", {}).get("accepted"))
    )


def main() -> None:
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != LOCKED_SHA:
        raise RuntimeError("trace-bracket CEGIS protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    tasks = []
    for model in ("depthsplat", "mvsplat"):
        for i, row in enumerate(pre["scenes"][model]):
            if valid(model, i, row["scene"]):
                print(json.dumps({"event": "skip_valid", "model": model, "scene_index": i}), flush=True)
            else:
                tasks.append((model, i, row["scene"]))

    pending = list(tasks)
    running = {}
    failures = []
    while pending or running:
        while pending and len(running) < len(GPUS):
            model, i, scene = pending.pop(0)
            used = {x["gpu"] for x in running.values()}
            gpu = next(g for g in GPUS if g not in used)
            log = LOG / f"{model}_scene{i}.log"
            fh = log.open("w")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            cmd = [
                str(PY), "experiments/trace_bracket_cegis.py", "--model", model,
                "--scene-index", str(i), "--device", "cuda:0",
            ]
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
            running[proc.pid] = {
                "proc": proc, "fh": fh, "gpu": gpu, "model": model, "i": i,
                "scene": scene, "log": str(log), "t": time.time(),
            }
            print(json.dumps({"event": "start", "pid": proc.pid, "gpu": gpu, "model": model, "scene_index": i, "scene": scene}), flush=True)
        time.sleep(1)
        for pid, row in list(running.items()):
            rc = row["proc"].poll()
            if rc is None:
                continue
            row["fh"].close()
            running.pop(pid)
            ok = rc == 0 and valid(row["model"], row["i"], row["scene"])
            print(json.dumps({
                "event": "done", "model": row["model"], "scene_index": row["i"],
                "gpu": row["gpu"], "rc": rc, "valid": ok,
                "elapsed_s": time.time() - row["t"], "log": row["log"],
            }), flush=True)
            if not ok:
                failures.append({k: row[k] for k in ("model", "i", "scene", "log")} | {"rc": rc})
    if failures:
        print(json.dumps({"failures": failures}, indent=2), flush=True)
        raise SystemExit(1)
    subprocess.check_call([str(PY), "experiments/summarize_trace_bracket_cegis.py"], cwd=ROOT)


if __name__ == "__main__":
    main()

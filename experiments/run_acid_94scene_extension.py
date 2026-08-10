#!/usr/bin/env python3
"""Resumable multi-GPU scheduler for the frozen 94-scene ACID extension."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "acid_94scene_manifest.json"
PREREG = ROOT / "experiments" / "acid_94scene_unit_prereg.json"
DATA = ROOT / "external_data" / "acid_mirror_discovery" / "test"
LOGDIR = ROOT / ".aris" / "acid94"
LOCKED_MANIFEST_SHA = "ab7d0605a9c37bdd8b6d06671d0837bcbba79767e2b8207a9fc77022b2a59c7e"
LOCKED_PREREG_SHA = "82afe84978ffa54fef56aa310dde14225592d484632656fe207ac2d8f80cb9cf"
PYTHON = ROOT / ".venv" / "bin" / "python"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def result_path(model: str, chunk: str) -> Path:
    stem = chunk.removesuffix(".torch")
    if model == "depthsplat":
        return ROOT / "results" / "acid_94scene" / model / f"depthsplat_combined_{stem}.json"
    if model == "mvsplat":
        return ROOT / "results" / "acid_94scene" / model / f"mvsplat_combined_{stem}.json"
    return ROOT / "results" / "acid_94scene" / model / f"f4splat_compiled_{stem}.json"


def gpu_candidates(limit: int = 5) -> list[int]:
    text = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"
    ], text=True)
    rows=[]
    for line in text.splitlines():
        i, mem = [int(x.strip()) for x in line.split(",")]
        # Avoid cards already carrying large unrelated jobs.
        if mem < 8192:
            rows.append((mem, i))
    rows.sort()
    out=[i for _,i in rows[:limit]]
    if not out:
        raise RuntimeError("no GPU with <8GB memory used")
    return out


def validate_data(manifest: dict) -> None:
    bad=[]
    for row in manifest["chunks"]:
        p=DATA/row["file"]
        if not p.exists() or p.stat().st_size != int(row["bytes"]):
            bad.append((row["file"],"missing_or_size")); continue
        if sha256(p) != row["lfs_sha256"]:
            bad.append((row["file"],"sha256"))
    if bad:
        raise RuntimeError(f"ACID frozen data validation failed: {bad}")


def validate_existing(path: Path, model: str, chunk: str, expected_scenes: set[str]) -> bool:
    if not path.exists(): return False
    try:
        x=json.loads(path.read_text())
        rows=x.get("rows",[])
        if {str(r.get("scene")) for r in rows} != expected_scenes:
            return False
        if x.get("metadata",{}).get("manifest_sha256") != LOCKED_MANIFEST_SHA:
            return False
        if x.get("metadata",{}).get("preregistration_sha256") != LOCKED_PREREG_SHA:
            return False
        return True
    except Exception:
        return False


def run_task(task: tuple[str,str,set[str]], gpu: int) -> tuple[str,str,int,float]:
    model, chunk, expected = task
    out=result_path(model,chunk)
    if validate_existing(out, model, chunk, expected):
        return model,chunk,0,0.0
    out.unlink(missing_ok=True)
    LOGDIR.mkdir(parents=True,exist_ok=True)
    log=LOGDIR/f"{model}_{chunk.removesuffix('.torch')}.log"
    cmd=[str(PYTHON),"experiments/acid_94scene_unit_gcg.py","--model",model,"--chunk",chunk,"--device","cuda:0"]
    env=os.environ.copy(); env["CUDA_VISIBLE_DEVICES"]=str(gpu)
    start=time.perf_counter()
    rc=1
    for attempt in (1,2):
        with log.open("a") as f:
            f.write(f"\n=== attempt {attempt} gpu {gpu} ===\n"); f.flush()
            rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc==0 and validate_existing(out,model,chunk,expected):
            break
        out.unlink(missing_ok=True)
    return model,chunk,rc,time.perf_counter()-start


def main() -> None:
    if sha256(MANIFEST)!=LOCKED_MANIFEST_SHA: raise RuntimeError("manifest hash changed")
    if sha256(PREREG)!=LOCKED_PREREG_SHA: raise RuntimeError("prereg hash changed")
    manifest=json.loads(MANIFEST.read_text())
    validate_data(manifest)
    print(json.dumps({"event":"data_verified","chunks":len(manifest["chunks"]),"scenes":len(manifest["scenes"])}),flush=True)
    scene_by_chunk={str(x["file"]):set(map(str,x["scene_keys"])) for x in manifest["chunks"]}
    # Interleave architectures so partial progress is scientifically interpretable.
    tasks=[]
    for row in manifest["chunks"]:
        chunk=str(row["file"])
        for model in ("depthsplat","mvsplat","f4splat"):
            tasks.append((model,chunk,scene_by_chunk[chunk]))
    pending=[t for t in tasks if not validate_existing(result_path(t[0],t[1]),t[0],t[1],t[2])]
    gpus=gpu_candidates(5)
    print(json.dumps({"event":"schedule","total_tasks":len(tasks),"pending":len(pending),"gpus":gpus}),flush=True)
    failures=[]; done=0
    with cf.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        future_to_gpu={}
        it=iter(pending)
        for gpu in gpus:
            try: t=next(it)
            except StopIteration: break
            future_to_gpu[ex.submit(run_task,t,gpu)]=(gpu,t)
        while future_to_gpu:
            finished,_=cf.wait(future_to_gpu,return_when=cf.FIRST_COMPLETED)
            for fut in finished:
                gpu,t=future_to_gpu.pop(fut)
                model,chunk,rc,elapsed=fut.result(); done+=1
                print(json.dumps({"event":"task_done","model":model,"chunk":chunk,"rc":rc,"elapsed_s":elapsed,"done_pending":done,"pending_total":len(pending)}),flush=True)
                if rc!=0: failures.append((model,chunk,rc))
                try: nt=next(it)
                except StopIteration: continue
                future_to_gpu[ex.submit(run_task,nt,gpu)]=(gpu,nt)
    if failures:
        print(json.dumps({"event":"failures","failures":failures}),flush=True)
        raise SystemExit(1)
    subprocess.check_call([str(PYTHON),"experiments/summarize_acid_94scene.py"],cwd=ROOT)
    print(json.dumps({"event":"complete","tasks":len(tasks)}),flush=True)


if __name__=="__main__":
    main()

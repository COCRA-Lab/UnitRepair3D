#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PY=ROOT/'.venv'/'bin'/'python'
PREREG=ROOT/'experiments'/'port_location_multiscene_replication_prereg.json'
OUT=ROOT/'results'/'port_location_multiscene'
LOG=ROOT/'.aris'/'port_location_multiscene'
GPUS=[0,1,2,3,4,5]


def valid(model,i,scene,locked):
    p=OUT/f'{model}_scene{i}.json'
    if not p.exists(): return False
    try: x=json.loads(p.read_text())
    except Exception: return False
    return x.get('metadata',{}).get('scene')==scene and x.get('metadata',{}).get('preregistration_sha256')==locked and bool(x.get('recovered_expected_port'))


def main():
    import hashlib
    locked=hashlib.sha256(PREREG.read_bytes()).hexdigest()
    pre=json.loads(PREREG.read_text()); OUT.mkdir(parents=True,exist_ok=True); LOG.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for model,cfg in pre['models'].items():
        for i,row in enumerate(cfg['scenes']):
            if valid(model,i,row['scene'],locked):
                print(json.dumps({'event':'skip_valid','model':model,'scene_index':i,'scene':row['scene']}),flush=True)
            else: tasks.append((model,i,row['scene']))
    pending=list(tasks); running={}; failures=[]; done=0
    while pending or running:
        while pending and len(running)<len(GPUS):
            model,i,scene=pending.pop(0); gpu=next(g for g in GPUS if g not in {v['gpu'] for v in running.values()})
            log=LOG/f'{model}_scene{i}.log'; fh=log.open('w')
            env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu)
            cmd=[str(PY),'experiments/port_location_multiscene_replication.py','--model',model,'--scene-index',str(i),'--device','cuda:0']
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fh,stderr=subprocess.STDOUT,text=True)
            running[proc.pid]={'proc':proc,'fh':fh,'gpu':gpu,'model':model,'i':i,'scene':scene,'log':str(log),'started':time.time()}
            print(json.dumps({'event':'start','pid':proc.pid,'gpu':gpu,'model':model,'scene_index':i,'scene':scene}),flush=True)
        time.sleep(1)
        for pid,row in list(running.items()):
            rc=row['proc'].poll()
            if rc is None: continue
            row['fh'].close(); elapsed=time.time()-row['started']; running.pop(pid); done+=1
            ok=rc==0 and valid(row['model'],row['i'],row['scene'],locked)
            print(json.dumps({'event':'done','model':row['model'],'scene_index':row['i'],'gpu':row['gpu'],'rc':rc,'valid':ok,'elapsed_s':elapsed,'done':done,'scheduled':len(tasks),'log':row['log']}),flush=True)
            if not ok: failures.append({k:row[k] for k in ('model','i','scene','log')}|{'rc':rc})
    if failures:
        print(json.dumps({'failures':failures},indent=2),flush=True); raise SystemExit(1)
    subprocess.check_call([str(PY),'experiments/summarize_port_location_multiscene.py'],cwd=ROOT)

if __name__=='__main__': main()

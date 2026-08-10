#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PY=ROOT/'.venv'/'bin'/'python'
P=ROOT/'experiments'/'repair_group_multiscene_replication_prereg.json'; LOCKED='a2607b6566882d492cd962c13bea2cff54844fd88c90a65a8d15b6927ee9ae40'
OUT=ROOT/'results'/'repair_group_multiscene'; LOG=ROOT/'.aris'/'repair_group_multiscene'; GPUS=[0,1,2,3,4,5]

def valid(model,i,scene):
    p=OUT/f'{model}_scene{i}.json'
    if not p.exists(): return False
    try: x=json.loads(p.read_text())
    except Exception: return False
    m=x.get('metadata',{}); ok=x.get('recovered_expected_subset') if model=='depthsplat' else x.get('recovered_expected_closure')
    return m.get('replication_preregistration_sha256')==LOCKED and m.get('scene')==scene and bool(ok)

def main():
    if hashlib.sha256(P.read_bytes()).hexdigest()!=LOCKED: raise RuntimeError('replication prereg changed')
    pre=json.loads(P.read_text()); OUT.mkdir(parents=True,exist_ok=True); LOG.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for model in ('depthsplat','mvsplat'):
        for i,row in enumerate(pre[model]['scenes']):
            if valid(model,i,row['scene']): print(json.dumps({'event':'skip_valid','model':model,'scene_index':i}),flush=True)
            else: tasks.append((model,i,row['scene']))
    pending=list(tasks); running={}; failures=[]; done=0
    while pending or running:
        while pending and len(running)<len(GPUS):
            model,i,scene=pending.pop(0); gpu=next(g for g in GPUS if g not in {v['gpu'] for v in running.values()}); log=LOG/f'{model}_scene{i}.log'; fh=log.open('w'); env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu)
            cmd=[str(PY),'experiments/repair_group_multiscene_replication.py','--model',model,'--scene-index',str(i),'--device','cuda:0']; proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fh,stderr=subprocess.STDOUT,text=True)
            running[proc.pid]={'proc':proc,'fh':fh,'gpu':gpu,'model':model,'i':i,'scene':scene,'log':str(log),'t':time.time()}; print(json.dumps({'event':'start','pid':proc.pid,'gpu':gpu,'model':model,'scene_index':i,'scene':scene}),flush=True)
        time.sleep(1)
        for pid,r in list(running.items()):
            rc=r['proc'].poll()
            if rc is None: continue
            r['fh'].close(); running.pop(pid); done+=1; ok=rc==0 and valid(r['model'],r['i'],r['scene']); print(json.dumps({'event':'done','model':r['model'],'scene_index':r['i'],'gpu':r['gpu'],'rc':rc,'valid':ok,'elapsed_s':time.time()-r['t'],'done':done,'scheduled':len(tasks),'log':r['log']}),flush=True)
            if not ok: failures.append({'model':r['model'],'scene_index':r['i'],'scene':r['scene'],'rc':rc,'log':r['log']})
    if failures: print(json.dumps({'failures':failures},indent=2),flush=True); raise SystemExit(1)
    subprocess.check_call([str(PY),'experiments/summarize_repair_group_multiscene.py'],cwd=ROOT)
if __name__=='__main__': main()

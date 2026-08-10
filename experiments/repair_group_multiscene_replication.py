#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments'))
import repair_group_hypothesis as G  # noqa: E402

PARENT=ROOT/'experiments'/'repair_group_hypothesis_prereg.json'
PARENT_SHA='6bdbbac48fac528813862bcad1a82828ed39429af7246010b35572a9bb286d89'
PREREG=ROOT/'experiments'/'repair_group_multiscene_replication_prereg.json'
LOCKED='a2607b6566882d492cd962c13bea2cff54844fd88c90a65a8d15b6927ee9ae40'
OUT=ROOT/'results'/'repair_group_multiscene'


def sha(p:Path)->str: return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['depthsplat','mvsplat'],required=True); ap.add_argument('--scene-index',type=int,required=True); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
    if sha(PARENT)!=PARENT_SHA: raise RuntimeError('parent grouping protocol changed')
    if sha(PREREG)!=LOCKED: raise RuntimeError('replication protocol changed')
    parent=json.loads(PARENT.read_text()); rep=json.loads(PREREG.read_text())
    rows=rep[args.model]['scenes']
    if not (0<=args.scene_index<len(rows)): raise IndexError(args.scene_index)
    scene_row=rows[args.scene_index]
    key='depthsplat_group_subset' if args.model=='depthsplat' else 'mvsplat_interface_grouping'
    cfg=copy.deepcopy(parent[key]); cfg['scene']={'chunk':scene_row['chunk'],'scene':scene_row['scene'],'views':2}
    out=OUT/f'{args.model}_scene{args.scene_index}.json'
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
    if args.model=='depthsplat': G.run_depthsplat(parent,device,cfg_override=cfg,output_path=out)
    else: G.run_mvsplat(parent,device,cfg_override=cfg,output_path=out)
    payload=json.loads(out.read_text())
    if payload['metadata']['scene']!=scene_row['scene'] or payload['metadata']['chunk']!=scene_row['chunk']: raise RuntimeError('scene identity mismatch')
    payload['metadata'].update({'replication_preregistration':str(PREREG.relative_to(ROOT)),'replication_preregistration_sha256':LOCKED,'parent_preregistration_sha256':PARENT_SHA,'replication_scene_index':args.scene_index})
    out.write_text(json.dumps(payload,indent=2)+'\n')
    ok=payload['recovered_expected_subset'] if args.model=='depthsplat' else payload['recovered_expected_closure']
    print(json.dumps({'result':str(out),'model':args.model,'scene_index':args.scene_index,'scene':scene_row['scene'],'recovered_expected_closure':ok},indent=2),flush=True)
    if not ok: raise SystemExit(1)

if __name__=='__main__': main()

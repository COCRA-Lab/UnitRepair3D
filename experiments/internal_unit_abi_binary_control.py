#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments'))
import internal_unit_abi_fault as F
PROTOCOL=ROOT/'experiments'/'internal_unit_abi_binary_control_protocol.json'

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['depthsplat','mvsplat'],required=True); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
 pre=json.loads(PROTOCOL.read_text())
 # Reuse the same benchmark implementation, but restrict the descriptive global
 # grid to native external scale; the only question here is exact local round-trip.
 pre={
   'scene':pre['scene'],
   'source_unit_over_checkpoint_unit':pre['source_unit_over_checkpoint_unit'],
   'global_compensation_scales':[1.0],
   'claim_boundary':pre['claim_boundary'],
 }
 device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 result=F.run_depthsplat(pre,device) if args.model=='depthsplat' else F.run_mvsplat(pre,device)
 payload={
   'metadata':{'protocol':str(PROTOCOL.relative_to(ROOT)),'protocol_sha256':hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), 'claim_boundary':pre['claim_boundary']},
   **result,
 }
 out=ROOT/'results'/f'internal_unit_abi_binary_control_{args.model}.json'; out.write_text(json.dumps(payload,indent=2)+'\n')
 print(json.dumps({'result':str(out),'local_link_metrics':result['local_link_metrics'],'local_link_all_le_1e-5':result['local_link_all_le_1e-5']},indent=2))
if __name__=='__main__': main()

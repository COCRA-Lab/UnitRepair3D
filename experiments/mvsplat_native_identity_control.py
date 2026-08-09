#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.run_mvsplat_gcg as H
import experiments.mvsplat_dimensional_render_all as MR
import experiments.mvsplat_21scene_unit_gcg as P


def rel_l2(a, b):
    return float((torch.sqrt((a-b).square().mean()) / torch.sqrt(b.square().mean()).clamp_min(1e-12)).item())


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--chunk',default='000021.torch'); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
    device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0)
    enc=H.make_encoder(device,2)
    examples=P.load_chunk_examples(args.chunk)
    scenes=P.scenes_for_chunk(args.chunk)
    rows=[]
    for scene in scenes:
        context=P.make_context(examples[scene],scene)
        target=P.make_target(examples[scene],scene,[int(x) for x in context['index'][0].tolist()])
        cdev=P.to_device(context,device)
        with torch.inference_mode():
            dump0={}; g0=enc(cdev,global_step=300000,deterministic=True,visualization_dump=dump0,scene_names=[scene])
            im0=MR.render_all(g0,target,device,render_chunk=3)
        state=MR.UnitState(); cleanup=MR.install_unit_wrapper(enc,state)
        try:
            MR.set_state(state,cdev,True)
            with torch.inference_mode():
                dump1={}; g1=enc(cdev,global_step=300000,deterministic=True,visualization_dump=dump1,scene_names=[scene])
                im1=MR.render_all(g1,target,device,render_chunk=3)
        finally:
            cleanup()
        row={
            'scene':scene,'unit_ratio_a':float(state.a),
            'depth_rel_l2':rel_l2(dump1['depth'],dump0['depth']),
            'means_rel_l2':rel_l2(g1.means,g0.means),
            'cov_rel_l2':rel_l2(g1.covariances,g0.covariances),
            'opacity_rel_l2':rel_l2(g1.opacities,g0.opacities),
            'rgb_mae':float((im1-im0).abs().mean().item()),
            'rgb_max_abs':float((im1-im0).abs().max().item()),
        }
        rows.append(row); print(json.dumps(row,sort_keys=True),flush=True)
        del g0,g1,im0,im1; torch.cuda.empty_cache()
    out={'metadata':{'chunk':args.chunk,'role':'native raw-vs-dimensional wrapper identity control'},'rows':rows}
    chunk_id = Path(args.chunk).stem
    p=ROOT/'results'/f'mvsplat_native_identity_{chunk_id}.json'; p.write_text(json.dumps(out,indent=2)+'\n'); print(f'RESULT_JSON={p}')

if __name__=='__main__': main()

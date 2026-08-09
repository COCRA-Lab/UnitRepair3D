#!/usr/bin/env python3
"""Validate compiler-generated UnitRepair against the established MVSplat wrapper.

This is a post-hoc *implementation equivalence* check, not a new success-threshold
experiment.  On the same frozen checkpoint and input, the generated declarative
repair must reproduce the hand-written dimensional wrapper numerically.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import experiments.run_mvsplat_gcg as H
import experiments.mvsplat_dimensional_render_all as MR
import experiments.mvsplat_21scene_unit_gcg as M21
from src.reconstruction_contracts import full_mvsplat_plan, plan_to_dict
from src.unit_repair import install_repair


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt((a-b).square().mean()).div(torch.sqrt(b.square().mean()).clamp_min(1e-12)).item())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a-b).abs().max().item())


def infer(encoder, state, context, scene, device):
    context_d=M21.to_device(context,device)
    MR.set_state(state, context_d, True)
    dump={}
    with torch.inference_mode():
        g=encoder(context_d,global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene])
    return g,dump['depth'],float(state.a)


def run(args):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0)
    scenes=M21.scenes_for_chunk(args.chunk); examples=M21.load_chunk_examples(args.chunk)
    scene=scenes[args.scene_offset]; context=M21.make_context(examples[scene],scene)
    target=M21.make_target(examples[scene],scene,[int(x) for x in context['index'][0].tolist()])
    scales=[1.0,0.5,2.0]

    encoder=H.make_encoder(device,2)
    manual_state=MR.UnitState(); manual_cleanup=MR.install_unit_wrapper(encoder,manual_state)
    manual={}
    try:
        for s in scales:
            xc=context if s==1.0 else M21.transform(context,s)
            xt=target if s==1.0 else M21.transform(target,s)
            g,d,a=infer(encoder,manual_state,xc,scene,device)
            with torch.inference_mode(): rgb=MR.render_all(g,xt,device,3)
            manual[s]=(g,d,rgb,a)
    finally:
        manual_cleanup()

    compiled_state=MR.UnitState(); plan=full_mvsplat_plan(encoder)
    installed=install_repair(encoder,plan,lambda:compiled_state.a)
    rows=[]
    try:
        for s in scales:
            xc=context if s==1.0 else M21.transform(context,s)
            xt=target if s==1.0 else M21.transform(target,s)
            g,d,a=infer(encoder,compiled_state,xc,scene,device)
            with torch.inference_mode(): rgb=MR.render_all(g,xt,device,3)
            gm,dm,rm,am=manual[s]
            row={
                'scale':s,'manual_a':am,'compiled_a':a,
                'depth_rel_l2':rel_l2(d,dm),'depth_max_abs':max_abs(d,dm),
                'means_rel_l2':rel_l2(g.means,gm.means),'means_max_abs':max_abs(g.means,gm.means),
                'cov_rel_l2':rel_l2(g.covariances,gm.covariances),'cov_max_abs':max_abs(g.covariances,gm.covariances),
                'opacity_rel_l2':rel_l2(g.opacities,gm.opacities),'opacity_max_abs':max_abs(g.opacities,gm.opacities),
                'rgb_mae':float((rgb-rm).abs().mean().item()),'rgb_max_abs':max_abs(rgb,rm),
            }
            rows.append(row); print(json.dumps(row,sort_keys=True),flush=True)
    finally:
        installed.close()

    out={
        'metadata':{'model':'MVSplat','scene':scene,'chunk':args.chunk,'checkpoint':'released','purpose':'compiler-vs-manual implementation equivalence'},
        'plan':plan_to_dict(plan),'rows':rows,
        'all_exact':all(all(row[k]==0.0 for k in row if k.endswith(('rel_l2','max_abs','mae'))) for row in rows),
    }
    path=ROOT/'results'/'mvsplat_unitrepair_compiler_validation.json'; path.write_text(json.dumps(out,indent=2)+'\n')
    print('RESULT_JSON='+str(path),flush=True)


def parse_args():
    p=argparse.ArgumentParser(); p.add_argument('--chunk',default='000021.torch'); p.add_argument('--scene-offset',type=int,default=0); p.add_argument('--device',default='cuda:0'); return p.parse_args()

if __name__=='__main__': run(parse_args())

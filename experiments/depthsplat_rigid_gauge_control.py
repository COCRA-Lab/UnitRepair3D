#!/usr/bin/env python3
"""Preregistered 21-scene rigid-world gauge controls for DepthSplat.

Translation and rotation represent the same physical scene in another world
frame.  Translation is evaluated in geometry and final RGB.  Rotation is
geometry-only because SH coefficients require a non-trivial SO(3) action that
is intentionally not implemented here.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import experiments.depthsplat_prevalence_unit_gcg as P
import experiments.depthsplat_prevalence_rgb_gcg as RGB
import experiments.depthsplat_quality as Q
import experiments.run_depthsplat_gcg as H

PREREG=ROOT/'experiments'/'dl3dv_rigid_gauge_control_prereg.json'
OUT_DIR=ROOT/'results'/'rigid_gauge_control'

def rotation_matrix(dtype=torch.float32):
    cfg=json.loads(PREREG.read_text())['transformations']['rotation']
    axis=torch.tensor(cfg['axis'],dtype=dtype); axis=axis/axis.norm(); th=float(cfg['angle_rad'])
    x,y,z=axis; zero=x*0
    K=torch.stack([torch.stack([zero,-z,y]),torch.stack([z,zero,-x]),torch.stack([-y,x,zero])])
    I=torch.eye(3,dtype=dtype)
    return I+math.sin(th)*K+(1-math.cos(th))*(K@K)

def clone_batch(c):
    return {k:(v.clone() if torch.is_tensor(v) else v) for k,v in c.items()}

def translate_batch(c,t):
    o=clone_batch(c); tt=torch.tensor(t,dtype=o['extrinsics'].dtype)
    o['extrinsics'][...,:3,3]+=tt
    return o

def rotate_batch(c,R):
    o=clone_batch(c); E=o['extrinsics']
    E[...,:3,:3]=torch.matmul(R,E[...,:3,:3])
    E[...,:3,3]=torch.matmul(R,E[...,:3,3].unsqueeze(-1)).squeeze(-1)
    return o

def rel2(a,b):
    return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))

def rigid_geometry(ref,got,kind,R=None,t=None):
    g0,g1=ref['gaussians'],got['gaussians']
    if kind=='translation':
        tt=torch.tensor(t,device=g1.means.device,dtype=g1.means.dtype)
        means=g1.means-tt
        cov=g1.covariances
    else:
        RR=R.to(device=g1.means.device,dtype=g1.means.dtype); Rt=RR.T
        means=torch.matmul(Rt,g1.means.unsqueeze(-1)).squeeze(-1)
        cov=torch.matmul(torch.matmul(Rt,g1.covariances),RR)
    return {
      'depth_rel_l2_after_undo':rel2(got['depths'],ref['depths']),
      'means_rel_l2_after_undo':rel2(means,g0.means),
      'cov_rel_l2_after_undo':rel2(cov,g0.covariances),
      'opacity_rel_l2':rel2(g1.opacities,g0.opacities),
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--chunk',required=True); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
    cfg=json.loads(PREREG.read_text()); manifest=json.loads(P.MANIFEST.read_text())
    allowed={x['file'] for x in manifest['chunks']}
    if args.chunk not in allowed: raise ValueError(f'{args.chunk} not preregistered')
    dev=torch.device(args.device); torch.cuda.set_device(dev); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
    examples=P.load_chunk_examples(args.chunk); scenes=P.scenes_for_chunk(args.chunk)
    if set(examples)!=set(scenes): raise ValueError('chunk/index scene mismatch')
    model=H.make_encoder(dev); R=rotation_matrix(); t=cfg['transformations']['translation']; rows=[]
    for scene in scenes:
        ex=examples[scene]; c0=P.make_context(ex,scene); inds=[int(x) for x in c0['index'][0].tolist()]; target0=RGB.make_target(ex,scene,inds)
        ct=translate_batch(c0,t); tt=translate_batch(target0,t); cr=rotate_batch(c0,R)
        with torch.inference_mode():
            ref=model(H.todev(c0,dev),global_step=0,deterministic=True,scene_names=[scene])
            pred_t=model(H.todev(ct,dev),global_step=0,deterministic=True,scene_names=[scene])
            pred_r=model(H.todev(cr,dev),global_step=0,deterministic=True,scene_names=[scene])
            ref_rgb=Q.render_gaussians(ref['gaussians'],H.todev(target0,dev),render_chunk=3)
            trans_rgb=Q.render_gaussians(pred_t['gaussians'],H.todev(tt,dev),render_chunk=3)
        row={
          'scene':scene,'chunk':args.chunk,'views':2,'context_indices':inds,
          'target_indices':[int(x) for x in target0['index'][0].tolist()],
          'translation':{'vector':t,'geometry':rigid_geometry(ref,pred_t,'translation',t=t),'rgb':RGB.aggregate(ref_rgb,trans_rgb)},
          'rotation':{'axis':cfg['transformations']['rotation']['axis'],'angle_rad':cfg['transformations']['rotation']['angle_rad'],'geometry':rigid_geometry(ref,pred_r,'rotation',R=R)},
        }
        rows.append(row); print(json.dumps({'event':'scene_done',**row},sort_keys=True),flush=True)
        del ref,pred_t,pred_r,ref_rgb,trans_rgb; torch.cuda.empty_cache()
    out={'metadata':{'preregistration':str(PREREG.relative_to(ROOT)),'chunk':args.chunk,'num_scenes':len(rows)},'rows':rows}
    OUT_DIR.mkdir(parents=True,exist_ok=True); p=OUT_DIR/f'depthsplat_rigid_{args.chunk.removesuffix(".torch")}.json'; p.write_text(json.dumps(out,indent=2)+'\n'); print(f'RESULT_JSON={p}',flush=True)
if __name__=='__main__': main()

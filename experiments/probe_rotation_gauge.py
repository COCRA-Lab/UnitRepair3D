"""Rigid-world rotation sanity probe for official DepthSplat and MVSplat encoders.

We intentionally do not compare SH coefficients directly: they live in a
non-trivial SO(3) representation. Geometry is compared only after undoing the
world rotation.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'experiments'))

def rotation(device):
    axis=torch.tensor([0.3,-0.7,0.6],device=device); axis=axis/axis.norm(); th=torch.tensor(0.83,device=device)
    x,y,z=axis; K=torch.stack([torch.stack([x*0,-z,y]),torch.stack([z,x*0,-x]),torch.stack([-y,x,x*0])])
    I=torch.eye(3,device=device); return I+torch.sin(th)*K+(1-torch.cos(th))*(K@K)

def rotate_context(c,R):
    o={k:(v.clone() if torch.is_tensor(v) else v) for k,v in c.items()}
    o['extrinsics'][...,:3,:3]=R.cpu()@o['extrinsics'][...,:3,:3]
    o['extrinsics'][...,:3,3]=(R.cpu()@o['extrinsics'][...,:3,3].unsqueeze(-1)).squeeze(-1)
    return o
def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def summarize(ref,got,R):
    g0=ref['gaussians']; g1=got['gaussians']; Rt=R.T
    m=(Rt@g1.means.unsqueeze(-1)).squeeze(-1)
    c=Rt@g1.covariances@R
    return {'depth_rel_l2':rel2(got['depths'],ref['depths']),'means_rel_l2_after_undo':rel2(m,g0.means),'cov_rel_l2_after_undo':rel2(c,g0.covariances),'opacity_rel_l2':rel2(g1.opacities,g0.opacities)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('baseline',choices=['depthsplat','mvsplat']); ap.add_argument('--scene-index',type=int,default=0); ap.add_argument('--views',type=int,default=2); ap.add_argument('--device',default='cuda:0'); a=ap.parse_args(); dev=torch.device(a.device); R=rotation(dev)
    if a.baseline=='depthsplat':
        import run_depthsplat_gcg as H; scene,c=H.load_context(a.scene_index,a.views); enc=H.make_encoder(dev)
        def run(x):
            with torch.inference_mode(): return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])
    else:
        import run_mvsplat_gcg as H; scene,c=H.load_context(a.scene_index,a.views); enc=H.make_encoder(dev,a.views)
        def run(x):
            dump={}
            with torch.inference_mode(): g=enc(H.todev(x,dev),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene])
            return {'gaussians':g,'depths':dump['depth']}
    ref=run(c); got=run(rotate_context(c,R)); print(json.dumps({'baseline':a.baseline,'scene':scene,'views':a.views,'angle_rad':0.83,**summarize(ref,got,R)},sort_keys=True))
if __name__=='__main__': main()

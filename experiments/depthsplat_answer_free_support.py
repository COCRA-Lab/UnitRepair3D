#!/usr/bin/env python3
"""Target-free data, render, metric, and typed-audit helpers for DepthSplat."""
from __future__ import annotations
import json,math
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
ROOT=Path(__file__).resolve().parents[1]
import sys; sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from src.contract_trace import ContractPortTracer,fit_contract_ports,rows_to_dict
import run_depthsplat_gcg as H
import depthsplat_quality as Q
DATA=ROOT/'external_data/depthsplat/dl3dv_480p_test_large/test'
IDX=ROOT/'third_party/depthsplat/assets/dl3dv_start_0_distance_50_ctx_2v_video_0_50.json'

def decode(x):return pil_to_tensor(Image.open(BytesIO(x.numpy().tobytes())).convert('RGB')).float()/255.
def load_example(chunk,scene):
 x=torch.load(DATA/chunk,map_location='cpu',weights_only=False); x=[x] if isinstance(x,dict) else x; return next(y for y in x if y.get('key')==scene)
def _views(ex,inds):
 c2w,K=H.convert_poses(ex['cameras']); ims=torch.stack([decode(ex['images'][int(i)]) for i in inds]); ims,K=H.rescale_and_crop(ims,K[inds],(256,448),depths=None)
 return {'image':ims[None],'intrinsics':K[None],'extrinsics':c2w[inds][None],'near':torch.full((1,len(inds)),.5),'far':torch.full((1,len(inds)),200.),'index':inds[None]}
def make_context(ex,scene):return _views(ex,torch.tensor(json.load(open(IDX))[scene]['context'],dtype=torch.long))
def make_target(ex,scene,ctx):
 cand=[int(i) for i in json.load(open(IDX))[scene]['target'] if int(i) not in set(ctx)]; pos=[math.floor(q*(len(cand)-1)) for q in (.25,.5,.75)]; inds=torch.tensor([cand[p] for p in pos],dtype=torch.long)
 if len(set(inds.tolist()))!=3:raise RuntimeError('duplicate target quantiles')
 return _views(ex,inds)
def span(x):return float((x['near'].float().reciprocal()-x['far'].float().reciprocal()).mean())
def max_abs(a,b):return float((a.float()-b.float()).abs().max().item())
def rel_l2(a,b):return float((torch.linalg.vector_norm((a.float()-b.float()).reshape(-1))/torch.linalg.vector_norm(b.float().reshape(-1)).clamp_min(1e-12)).item())
def rgb_mae(a,b):return float((a.clamp(0,1)-b.clamp(0,1)).abs().mean().item())
def render(g,t,dev):
 with torch.inference_mode():return Q.render_gaussians(g,H.todev(t,dev),render_chunk=3)
def gaussian_diffs(g,r):
 out={}
 for f in ('means','covariances','harmonics','opacities','scales','rotations'):
  if hasattr(g,f) and hasattr(r,f) and torch.is_tensor(getattr(g,f)):out[f]=max_abs(getattr(g,f),getattr(r,f))
 return out
def typed_audit(model,contracts,infer,ctx,scales,state,gap):
 tr=ContractPortTracer(model,contracts).install(); rs=span(ctx)
 try:
  def cap(x):state['a']=span(x)/rs;tr.clear();infer(x);return tr.snapshot(),tr.execution_order(),dict(tr.endpoints)
  ref,order,eps=cap(ctx);obs=[];rat={'1.0':state['a']}
  for s in scales:
   got,o,e=cap(H.transform(ctx,s))
   if o!=order or set(e)!=set(eps):raise RuntimeError('typed endpoint/order changed')
   obs.append((s,got));rat[str(s)]=state['a']
  rows=fit_contract_ports(eps,order,ref,obs)
  return {'failed_typed_ports':sum(r.failed(gap) for r in rows),'total_typed_ports':len(rows),'rows':rows_to_dict(rows,gap)},rat
 finally:tr.close()

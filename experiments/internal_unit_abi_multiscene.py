#!/usr/bin/env python3
"""Independent-scene replication for internal physical-unit ABI faults."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments'))
import internal_unit_abi_fault as F
PROTOCOL=ROOT/'experiments'/'internal_unit_abi_multiscene_protocol.json'
LOCKED_SHA='c04bb7d0d5100ec9a662433711958b180d8b7300aa10a293a6b26ed1cb527bc4'

def rel_l2(a,b):
 return F.rel_l2(a,b)
def metrics_depth(out,rgb,ref,ref_rgb):
 return {
  'rgb_mae':F.rgb_mae(rgb,ref_rgb),
  'depth_rel_l2':rel_l2(out['depths'],ref['depths']),
  'means_rel_l2':rel_l2(out['gaussians'].means,ref['gaussians'].means),
  'cov_rel_l2':rel_l2(out['gaussians'].covariances,ref['gaussians'].covariances),
 }
def metrics_mv(g,depth,rgb,ref_g,ref_depth,ref_rgb):
 return {
  'rgb_mae':F.rgb_mae(rgb,ref_rgb),
  'depth_rel_l2':rel_l2(depth,ref_depth),
  'means_rel_l2':rel_l2(g.means,ref_g.means),
  'cov_rel_l2':rel_l2(g.covariances,ref_g.covariances),
 }
def maxerr(m): return max(float(v) for v in m.values())

def run_depth(scene_row,pre,device):
 import depthsplat_prevalence_unit_gcg as P
 import depthsplat_prevalence_rgb_gcg as RGB
 import depthsplat_quality as Q
 import run_depthsplat_gcg as H
 ex=P.load_chunk_examples(scene_row['chunk'])[scene_row['scene']]
 context=P.make_context(ex,scene_row['scene']); target=RGB.make_target(ex,scene_row['scene'],[int(x) for x in context['index'][0]])
 model=H.make_encoder(device)
 def infer():
  with torch.inference_mode(): return model(H.todev(context,device),global_step=0,deterministic=True,scene_names=[scene_row['scene']])
 def render(out):
  with torch.inference_mode(): return Q.render_gaussians(out['gaussians'],H.todev(target,device),render_chunk=3)
 ref=infer(); ref_rgb=render(ref)
 def condition(ratio,link):
  with F.internal_channel_abi(model.gaussian_regressor,channel=3,exponent=1,source_over_target=ratio,link=link):
   o=infer(); im=render(o)
  return metrics_depth(o,im,ref,ref_rgb)
 return condition(pre['centimeter_source_unit_over_checkpoint_unit'],False), condition(pre['centimeter_source_unit_over_checkpoint_unit'],True), condition(pre['binary_source_unit_over_checkpoint_unit'],True)

def run_mv(scene_row,pre,device):
 import mvsplat_21scene_unit_gcg as R
 import mvsplat_dimensional_render_all as MR
 import run_mvsplat_gcg as H
 ex=R.load_chunk_examples(scene_row['chunk'])[scene_row['scene']]
 context=R.make_context(ex,scene_row['scene']); target=R.make_target(ex,scene_row['scene'],[int(x) for x in context['index'][0]])
 model=H.make_encoder(device,2); ch=3+int(model.cfg.depth_unet_feat_dim)
 def infer():
  dump={}
  with torch.inference_mode(): g=model(R.to_device(context,device),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene_row['scene']])
  return g,dump['depth']
 def render(g):
  with torch.inference_mode(): return MR.render_all(g,target,device,render_chunk=3)
 ref_g,ref_d=infer(); ref_rgb=render(ref_g)
 def condition(ratio,link):
  with F.internal_channel_abi(model.depth_predictor.refine_unet,channel=ch,exponent=-1,source_over_target=ratio,link=link):
   g,d=infer(); im=render(g)
  return metrics_mv(g,d,im,ref_g,ref_d,ref_rgb)
 return condition(pre['centimeter_source_unit_over_checkpoint_unit'],False), condition(pre['centimeter_source_unit_over_checkpoint_unit'],True), condition(pre['binary_source_unit_over_checkpoint_unit'],True)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['depthsplat','mvsplat'],required=True); ap.add_argument('--scene-index',type=int,required=True,choices=range(4)); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
 if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()!=LOCKED_SHA: raise RuntimeError('multiscene ABI protocol changed after freeze')
 pre=json.loads(PROTOCOL.read_text()); scene=pre['scenes'][args.scene_index]
 device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 fault,local,binary=(run_depth(scene,pre,device) if args.model=='depthsplat' else run_mv(scene,pre,device))
 fmax=maxerr(fault); lmax=maxerr(local); improvement=fmax/max(lmax,1e-30)
 acc=pre['acceptance']; checks={
  'fault_material':fmax>=float(acc['centimeter_fault_max_error_gte']),
  'local_cm_bounded':lmax<float(acc['centimeter_local_max_error_lt']),
  'local_improvement':improvement>float(acc['centimeter_minimax_improvement_gt']),
  'binary_exact':all(float(v)==0.0 for v in binary.values()),
 }
 payload={'metadata':{'protocol':str(PROTOCOL.relative_to(ROOT)),'protocol_sha256':LOCKED_SHA,'model':args.model,'scene_index':args.scene_index,**scene,'claim_boundary':pre['claim_boundary']},'centimeter_fault':fault,'centimeter_fault_max_error':fmax,'centimeter_local':local,'centimeter_local_max_error':lmax,'centimeter_minimax_improvement':improvement,'binary_local':binary,'checks':checks,'all_pass':all(checks.values())}
 out=ROOT/'results'/f'internal_unit_abi_multiscene_{args.model}_{args.scene_index}.json'; out.write_text(json.dumps(payload,indent=2)+'\n')
 print(json.dumps({'result':str(out),'model':args.model,'scene_index':args.scene_index,'fault_max':fmax,'local_max':lmax,'improvement':improvement,'binary_exact':checks['binary_exact'],'all_pass':payload['all_pass']},indent=2))
 if not payload['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()

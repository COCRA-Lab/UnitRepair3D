#!/usr/bin/env python3
"""Development: answer-free paired residual-interface synthesis for MVSplat.

The learned target contract is not read from UnitRepair specs. Two process-
isolated generators receive only a broad ``depth_predictor`` scope and emit
mixed-input and compact-output candidates. The evaluator crosses generated
input locations, output locations, and k in {-2,-1,0,1,2} under one supplied
residual-interface relation k_input == k_output. Candidates must satisfy exact
native identity, their own typed orbit, and independent RGB/depth/means/cov
laws. The previously validated projective minimum-Z literal is held fixed; this
experiment targets learned residual-interface synthesis, not whole-program
literal discovery.
"""
from __future__ import annotations
import argparse, json, math, subprocess, sys, tempfile
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]

# Import generic UnitRepair machinery before loading MVSplat's namespace package.
from src.contract_trace import ContractPortTracer, fit_contract_ports, first_failing_typed_port, rows_to_dict
from src.repair_validation import BoundaryLawCheck, certify_repair_candidate, select_unique_hypothesis
from src.unit_repair import ChannelRule, FunctionLiteralContract, ModuleContract, TensorPort, install_repair, synthesize_plan

import run_mvsplat_gcg as H
import mvsplat_dimensional_render_all as MR

DATA=ROOT/'external_data/depthsplat/dl3dv_480p_test_large/test'
EVAL_INDEX=ROOT/'third_party/depthsplat/assets/dl3dv_start_0_distance_50_ctx_2v_video_0_50.json'
IN_GEN=ROOT/'experiments/mvsplat_untyped_scope_input_generate.py'
OUT_GEN=ROOT/'experiments/mvsplat_untyped_scope_output_generate.py'
OUT=ROOT/'results/mvsplat_joint_residual_interface_synthesis.json'
DEV={
 'chunk':'000034.torch',
 'scene':'c076929db6501cf7ebe386c70e6d77ea3af844a745e794f2ec17c981c465a69b',
 'scope':'depth_predictor',
 'generator_scales':[0.5,2.0],
 'certificate_scales':[0.5,2.0],
 'candidate_exponents':[-2,-1,0,1,2],
 'typed_gap':0.05,
 'gates':{'rgb':0.005,'depth':0.02,'means':0.02,'cov':0.03},
}


def load_examples(chunk):
 payload=torch.load(DATA/chunk,map_location='cpu',weights_only=False)
 if isinstance(payload,dict): payload=[payload]
 return {x['key']:x for x in payload}

def pose_images(example,inds):
 c2w,K=H.convert_poses(example['cameras']); imgs=torch.stack([H.decode(example['images'][int(i)]) for i in inds]); imgs,K=H.rescale_and_crop(imgs,K[inds],(256,448)); return c2w[inds],K,imgs

def make_context(example,scene):
 official=json.load(open(EVAL_INDEX)); inds=torch.tensor(official[scene]['context'],dtype=torch.long); ext,K,img=pose_images(example,inds)
 return {'image':img[None],'intrinsics':K[None],'extrinsics':ext[None],'near':torch.full((1,len(inds)),.5),'far':torch.full((1,len(inds)),200.),'index':inds[None]}

def make_target(example,scene,context_indices):
 official=json.load(open(EVAL_INDEX)); context=set(context_indices); cand=[int(x) for x in official[scene]['target'] if int(x) not in context]; pos=[math.floor(q*(len(cand)-1)) for q in (.25,.5,.75)]; inds=torch.tensor([cand[p] for p in pos],dtype=torch.long); ext,K,img=pose_images(example,inds)
 return {'image':img[None],'intrinsics':K[None],'extrinsics':ext[None],'near':torch.full((1,len(inds)),.5),'far':torch.full((1,len(inds)),200.),'index':inds[None]}

def transform(batch,s):
 out={k:(v.clone() if torch.is_tensor(v) else v) for k,v in batch.items()}; out['extrinsics'][...,:3,3]*=s; out['near']*=s; out['far']*=s; return out

def inverse_span(c): return float((c['near'].float().reciprocal()-c['far'].float().reciprocal()).mean())
def rel_l2(a,b): return float(torch.linalg.vector_norm((a.float()-b.float()).reshape(-1))/torch.linalg.vector_norm(b.float().reshape(-1)).clamp_min(1e-12))
def max_abs(a,b): return float((a.float()-b.float()).abs().max())
def rgb_mae(a,b): return float((a.clamp(0,1)-b.clamp(0,1)).abs().mean())
def summary(rows,thr):
 first=first_failing_typed_port(rows,semantic_gap_threshold=thr)
 return {'first_failure':None if first is None else {'execution_index':first.execution_index,'contract_name':first.endpoint.contract_name,'module_path':first.endpoint.module_path,'side':first.endpoint.side,'semantic_exponent':first.endpoint.semantic_exponent,'best_fit_exponent':first.best_fit_exponent,'best_fit_gap':first.best_fit_gap,'semantic_gap':first.semantic_gap},'failed_typed_ports':sum(r.failed(thr) for r in rows),'total_typed_ports':len(rows),'rows':rows_to_dict(rows,thr)}

def input_contract(module,ch,k):
 return ModuleContract(name=f'synth input {module}:ch{ch}:L^{k}',module_path=module,input_ports=(TensorPort(arg_index=0,rules=(ChannelRule(exponent=k,start=ch,stop=ch+1,channel_dim=1,label=f'generated input ch{ch}:L^{k}'),)),),trace_nodes=(f'synth_in_{ch}',),repair_group='synthesized_residual_pair')
def output_contract(module,ch,k):
 return ModuleContract(name=f'synth output {module}:ch{ch}:L^{k}',module_path=module,output_rules=(ChannelRule(exponent=k,start=ch,stop=ch+1,channel_dim=1,label=f'generated output ch{ch}:L^{k}'),),trace_nodes=(f'synth_out_{ch}',),repair_group='synthesized_residual_pair')


def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); a=ap.parse_args(); dev=torch.device(a.device); torch.cuda.set_device(dev); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 with tempfile.TemporaryDirectory(prefix='ur3d_mvs_residual_') as td:
  td=Path(td); ip=td/'input.json'; op=td/'output.json'
  subprocess.run([sys.executable,str(IN_GEN),'--chunk',DEV['chunk'],'--scene',DEV['scene'],'--scope-prefix',DEV['scope'],'--scales',*[str(x) for x in DEV['generator_scales']],'--device',a.device,'--out',str(ip)],check=True)
  subprocess.run([sys.executable,str(OUT_GEN),'--chunk',DEV['chunk'],'--scene',DEV['scene'],'--scope-prefix',DEV['scope'],'--scales',*[str(x) for x in DEV['generator_scales']],'--device',a.device,'--out',str(op)],check=True)
  ig=json.load(open(ip)); og=json.load(open(op))
 for key in ('imports_unitrepair_contracts','reads_semantic_spec','reads_expected_input_module','reads_expected_input_channel','reads_expected_exponent','reads_repair_group','reads_expected_closure'):
  if ig['metadata'].get(key,False): raise RuntimeError(f'input generator semantic leak: {key}')
 for key in ('imports_unitrepair_contracts','reads_semantic_spec','reads_expected_output_module','reads_expected_output_channel','reads_expected_exponent'):
  if og['metadata'].get(key,False): raise RuntimeError(f'output generator semantic leak: {key}')
 forbidden=[m for m in sys.modules if 'reconstruction_contracts' in m or 'mvsplat_port_location_heldout' in m or 'contract_hypothesis' in m]
 if forbidden: raise RuntimeError(f'semantic-answer module loaded: {forbidden}')
 input_module=ig['selected_interface']['module_path']; input_channels=[int(x) for x in ig['generated_candidate_channels']]
 output_locations=[(f['module_path'],int(ch)) for f in og['candidate_frontiers'] for ch in f['candidate_channels']]
 if not input_channels or not output_locations: raise RuntimeError('empty generated candidate set')
 examples=load_examples(DEV['chunk']); ex=examples[DEV['scene']]; context=make_context(ex,DEV['scene']); ci=[int(x) for x in context['index'][0].tolist()]; target=make_target(ex,DEV['scene'],ci)
 model=H.make_encoder(dev,2)
 def infer(c):
  dump={}
  with torch.inference_mode(): g=model(H.todev(c,dev),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[DEV['scene']])
  return g,dump['depth']
 ref_g,ref_d=infer(context)
 with torch.inference_mode(): ref_rgb=MR.render_all(ref_g,target,dev,render_chunk=3)
 refspan=inverse_span(context)
 # Fixed, previously validated non-target carrier. No learned input/output location/type is read here.
 literal=FunctionLiteralContract(name='fixed established projective minimum-Z carrier',module='src.model.encoder.costvolume.depth_predictor_multiview',function='warp_with_pose_depth_candidates',kwarg_name='clamp_min_depth',exponent=1,default_value=0.001,trace_nodes=('fixed_projective_literal',))
 candidates={}; certs={}
 for ich in input_channels:
  for omod,och in output_locations:
   for k0 in DEV['candidate_exponents']:
    k=int(k0); label=f'in:{input_module}:ch{ich}|out:{omod}:ch{och}|L^{k}'; contracts=(input_contract(input_module,ich,k),output_contract(omod,och,k)); plan=synthesize_plan(contracts,(literal,),source=f'answer-free residual-interface synthesis {label}'); state={'a':1.}; installed=install_repair(model,plan,lambda:state['a']); tracer=ContractPortTracer(model,contracts).install()
    try:
     state['a']=1.; tracer.clear(); ng,nd=infer(context); tref=tracer.snapshot(); order=tracer.execution_order(); endpoints=dict(tracer.endpoints)
     with torch.inference_mode(): nrgb=MR.render_all(ng,target,dev,render_chunk=3)
     native={'depth':max_abs(nd,ref_d),'means':max_abs(ng.means,ref_g.means),'cov':max_abs(ng.covariances,ref_g.covariances),'opacity':max_abs(ng.opacities,ref_g.opacities),'rgb':max_abs(nrgb,ref_rgb)}; obs=[]; boundary={}
     for s0 in DEV['certificate_scales']:
      s=float(s0); sc=transform(context,s); st=transform(target,s); state['a']=inverse_span(sc)/refspan; tracer.clear(); g,d=infer(sc); snap=tracer.snapshot()
      if tracer.execution_order()!=order or set(tracer.endpoints)!=set(endpoints): raise RuntimeError('candidate trace topology changed under unit action')
      obs.append((s,snap))
      with torch.inference_mode(): rgb=MR.render_all(g,st,dev,render_chunk=3)
      boundary[str(s)]={'rgb_mae':rgb_mae(rgb,ref_rgb),'depth':rel_l2(d/s,ref_d),'means':rel_l2(g.means/s,ref_g.means),'cov':rel_l2(g.covariances/(s*s),ref_g.covariances)}
     audit=summary(fit_contract_ports(endpoints,order,tref,obs),DEV['typed_gap'])
    finally:
     tracer.close(); installed.close()
    mx={q:max(z[q] for z in boundary.values()) for q in ('rgb_mae','depth','means','cov')}; native_exact=all(v==0. for v in native.values()); cert=certify_repair_candidate(native_identity=native_exact,typed_closure=audit['failed_typed_ports']==0,boundary_checks=(BoundaryLawCheck('rendered_RGB_L0',mx['rgb_mae']<DEV['gates']['rgb'],mx['rgb_mae'],DEV['gates']['rgb']),BoundaryLawCheck('depth_L1',mx['depth']<DEV['gates']['depth'],mx['depth'],DEV['gates']['depth']),BoundaryLawCheck('Gaussian_means_L1',mx['means']<DEV['gates']['means'],mx['means'],DEV['gates']['means']),BoundaryLawCheck('Gaussian_covariance_L2',mx['cov']<DEV['gates']['cov'],mx['cov'],DEV['gates']['cov']))); certs[label]=cert; candidates[label]={'input_module':input_module,'input_channel':ich,'output_module':omod,'output_channel':och,'shared_hypothesized_exponent':k,'residual_template_relation':'k_input == k_output','native_identity':native,'typed_reaudit':audit,'boundary':boundary,'certificate':cert.to_dict()}; print(json.dumps({'candidate':label,'accepted':cert.accepted,'typed_failures':audit['failed_typed_ports'],'maxima':mx},sort_keys=True),flush=True)
 sel=select_unique_hypothesis(certs); payload={'metadata':{'role':'development study; not prospective','chunk':DEV['chunk'],'scene':DEV['scene'],'declared_broad_learned_scope':DEV['scope'],'input_generator':str(IN_GEN.relative_to(ROOT)),'input_generator_metadata':ig['metadata'],'output_generator':str(OUT_GEN.relative_to(ROOT)),'output_generator_metadata':og['metadata'],'learned_target_contract_spec_read':False,'source_repair_group_read':False,'expected_closure_read':False,'expected_input_location_read':False,'expected_output_location_read':False,'expected_exponent_read':False,'residual_template_relation':'k_input == k_output','fixed_non_target_carriers':['projective minimum-Z literal L^1'],'claim_boundary':'joint learned residual-interface location/type/closure synthesis inside a declared depth_predictor scope; projective literal remains an established fixed carrier'},'generated_input_interface':ig['selected_interface'],'generated_input_channels':input_channels,'generated_output_frontiers':og['candidate_frontiers'],'candidate_exponents':DEV['candidate_exponents'],'candidate_count':len(candidates),'selection':sel.to_dict(),'candidates':candidates}
 OUT.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps({'result':str(OUT),'candidate_count':len(candidates),'selection':sel.to_dict()},indent=2),flush=True); raise SystemExit(0 if sel.unique else 1)
if __name__=='__main__':main()

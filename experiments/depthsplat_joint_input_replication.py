#!/usr/bin/env python3
"""Prospective answer-free replication of DepthSplat joint input contract synthesis."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import depthsplat_port_location_heldout as D
from src.unit_repair import ChannelRule,ModuleContract,TensorPort
P=ROOT/'experiments/depthsplat_joint_input_replication_protocol.json'
LOCKED='1122329353379cdae6e2008b379bbcc6c41385e13404d24ac821711609b30356'
OUT=ROOT/'results/depthsplat_joint_input_replication'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mk_contract(module,ch,k):
 return ModuleContract(name=f'joint input candidate ch{ch}:L^{k}',module_path=module,input_ports=(TensorPort(arg_index=0,rules=(ChannelRule(exponent=k,start=ch,stop=ch+1,channel_dim=1,label=f'ch{ch}:L^{k}'),)),),trace_nodes=(f'joint_input_ch{ch}',),repair_group='joint_input_candidate')

def run(idx,device_name):
 if sha(P)!=LOCKED: raise RuntimeError('joint-input protocol changed after freeze')
 pre=json.load(open(P)); gen_path=ROOT/pre['candidate_generator']
 if sha(gen_path)!=pre['candidate_generator_sha256']: raise RuntimeError('candidate generator changed after freeze')
 if pre['expected_target_visible_to_runner'] is not False: raise RuntimeError('execution protocol exposes expected target')
 spec=pre['scenes'][idx]; dev=torch.device(device_name); torch.cuda.set_device(dev); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 with tempfile.TemporaryDirectory(prefix=f'ur3d_ds_joint_rep_{idx}_') as td:
  gp=Path(td)/'candidates.json'; subprocess.run([sys.executable,str(gen_path),'--chunk',spec['chunk'],'--scene',spec['scene'],'--module-path',pre['declared_method_boundary'],'--scales',*[str(x) for x in pre['candidate_generator_scales']],'--device',device_name,'--out',str(gp)],check=True); gen=json.load(open(gp))
 if gen['metadata']['imports_unitrepair_contracts'] or gen['metadata']['reads_semantic_spec'] or gen['metadata']['reads_expected_channel'] or gen['metadata']['reads_expected_exponent']: raise RuntimeError('semantic leak in candidate generation')
 channels=[int(x) for x in gen['generated_candidate_channels']]
 examples=D.P.load_chunk_examples(spec['chunk']); context=D.P.make_context(examples[spec['scene']],spec['scene']); ci=[int(x) for x in context['index'][0].tolist()]; target=D.RGB.make_target(examples[spec['scene']],spec['scene'],ci); target_dev=D.H.todev(target,dev)
 model=D.H.make_encoder(dev); base,literals=D.depthsplat_contracts(model); fixed=tuple(c for c in base if c.module_path!=pre['declared_method_boundary']); removed=tuple(c for c in base if c.module_path==pre['declared_method_boundary'])
 if len(removed)!=1: raise RuntimeError('expected exactly one live target-boundary contract')
 def infer(batch):
  with torch.inference_mode(): return model(D.H.todev(batch,dev),global_step=0,deterministic=True,scene_names=[spec['scene']])
 ref=infer(context)
 with torch.inference_mode(): ref_rgb=D.Q.render_gaussians(ref['gaussians'],target_dev,render_chunk=3)
 backend=D.A.load_backend('depthsplat')[2]; ref_span=D.A.inverse_span(context); candidates={}; certs={}; scales=[float(x) for x in pre['unit_scales']]; gate=float(pre['boundary_thresholds']['rendered_rgb_mae_lt']); typed_gap=float(pre['boundary_thresholds']['typed_gap_lt'])
 for ch in channels:
  for k0 in pre['candidate_exponents']:
   k=int(k0); label=f'ch{ch}|L^{k}'; contracts=fixed+(mk_contract(pre['declared_method_boundary'],ch,k),); plan=D.synthesize_plan(contracts,literals,source=f'DepthSplat joint-input replication {idx} {label}'); state={'a':1.}; installed=D.install_repair(model,plan,lambda:state['a']); tracer=D.ContractPortTracer(model,contracts).install()
   try:
    tref,obs,order,endpoints,ratios=D.A.capture_suite(model,tracer,D.H,backend,context,spec['scene'],dev,scales,state=state); audit=D.A.summarize(D.fit_contract_ports(endpoints,order,tref,obs),typed_gap)
    state['a']=1.; native=infer(context)
    with torch.inference_mode(): native_rgb=D.Q.render_gaussians(native['gaussians'],target_dev,render_chunk=3)
    nid={'depth':D.max_abs(native['depths'],ref['depths']),'means':D.max_abs(native['gaussians'].means,ref['gaussians'].means),'cov':D.max_abs(native['gaussians'].covariances,ref['gaussians'].covariances),'opacity':D.max_abs(native['gaussians'].opacities,ref['gaussians'].opacities),'rgb':D.max_abs(native_rgb,ref_rgb)}; boundary={}
    for s in scales:
     sc=D.H.transform(context,s); st=D.H.transform(target,s); state['a']=D.A.inverse_span(sc)/ref_span; pred=infer(sc)
     with torch.inference_mode(): rgb=D.Q.render_gaussians(pred['gaussians'],D.H.todev(st,dev),render_chunk=3)
     boundary[str(s)]={'rgb_mae':D.rgb_mae(rgb,ref_rgb),'depth':D.rel_l2(pred['depths']/s,ref['depths']),'means':D.rel_l2(pred['gaussians'].means/s,ref['gaussians'].means),'cov':D.rel_l2(pred['gaussians'].covariances/(s*s),ref['gaussians'].covariances)}
   finally: tracer.close(); installed.close()
   mx=max(z['rgb_mae'] for z in boundary.values()); native_exact=all(v==0 for v in nid.values()); cert=D.certify_repair_candidate(native_identity=native_exact,typed_closure=audit['failed_typed_ports']==0,boundary_checks=(D.BoundaryLawCheck('rendered_RGB_L0',mx<gate,mx,gate),)); certs[label]=cert; candidates[label]={'channel':ch,'hypothesized_exponent':k,'typed_reaudit':audit,'native_identity':nid,'unit_ratios':ratios,'boundary':boundary,'certificate':cert.to_dict()}; print(json.dumps({'scene_index':idx,'candidate':label,'accepted':cert.accepted,'typed_failures':audit['failed_typed_ports'],'max_rgb':mx},sort_keys=True),flush=True)
 sel=D.select_unique_hypothesis(certs); payload={'metadata':{'protocol':str(P.relative_to(ROOT)),'protocol_sha256':LOCKED,'scene_index':idx,'chunk':spec['chunk'],'scene':spec['scene'],'context_indices':ci,'target_indices':[int(x) for x in target['index'][0].tolist()],'declared_method_boundary':pre['declared_method_boundary'],'candidate_generator_isolated':True,'candidate_generator_metadata':gen['metadata'],'expected_target_visible_to_runner':False,'target_live_contract_rule_read_for_search':False,'other_semantic_contracts_fixed':True,'claim_boundary':pre['claim_boundary']},'generator_anomaly':gen['anomaly'],'generator_channel_orbits':gen['channel_orbits'],'generated_candidate_channels':channels,'candidate_exponents':pre['candidate_exponents'],'candidate_count':len(candidates),'selection':sel.to_dict(),'candidates':candidates}; OUT.mkdir(parents=True,exist_ok=True); op=OUT/f'scene{idx}.json'; op.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps({'result':str(op),'selection':sel.to_dict()},indent=2)); return payload

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,choices=range(4),required=True); ap.add_argument('--device',default='cuda:0'); a=ap.parse_args(); x=run(a.scene_index,a.device); raise SystemExit(0 if x['selection']['unique'] else 1)
if __name__=='__main__': main()

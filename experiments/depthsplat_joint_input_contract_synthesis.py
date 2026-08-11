#!/usr/bin/env python3
"""Development: joint DepthSplat input-channel + L^k contract synthesis."""
from __future__ import annotations
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import depthsplat_port_location_heldout as D  # reuse inference/certificate helpers
from src.unit_repair import ChannelRule,ModuleContract,TensorPort

GEN=ROOT/'experiments/depthsplat_untyped_regressor_generate.py'
OUT=ROOT/'results/depthsplat_joint_input_contract_synthesis.json'
DEV=dict(chunk='000015.torch',scene='4ae797d07b6d1644c9db6919c8cc8c0d28d72be45108ac7a3abf8dc21b599d83',module='gaussian_regressor',scales=[.25,.5,2.,4.],gen_scales=[.5,2.],exponents=[-2,-1,0,1,2],rgb_gate=.002)

def contract(ch,k):
 return ModuleContract(name=f'joint input ch{ch}:L^{k}',module_path=DEV['module'],input_ports=(TensorPort(arg_index=0,rules=(ChannelRule(exponent=k,start=ch,stop=ch+1,channel_dim=1,label=f'ch{ch}:L^{k}'),)),),trace_nodes=(f'joint_input_ch{ch}',),repair_group='joint_input_candidate')

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); a=ap.parse_args()
 dev=torch.device(a.device); torch.cuda.set_device(dev); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 # Location generation happens in a separate process before semantic contracts are loaded here.
 with tempfile.TemporaryDirectory(prefix='ur3d_ds_joint_input_') as td:
  p=Path(td)/'candidates.json'
  subprocess.run([sys.executable,str(GEN),'--chunk',DEV['chunk'],'--scene',DEV['scene'],'--module-path',DEV['module'],'--scales',*[str(x) for x in DEV['gen_scales']],'--device',a.device,'--out',str(p)],check=True)
  gen=json.load(open(p))
 if gen['metadata']['imports_unitrepair_contracts'] or gen['metadata']['reads_semantic_spec'] or gen['metadata']['reads_expected_channel'] or gen['metadata']['reads_expected_exponent']: raise RuntimeError('semantic leak in location generator')
 channels=[int(x) for x in gen['generated_candidate_channels']]
 examples=D.P.load_chunk_examples(DEV['chunk']); context=D.P.make_context(examples[DEV['scene']],DEV['scene']); ci=[int(x) for x in context['index'][0].tolist()]; target=D.RGB.make_target(examples[DEV['scene']],DEV['scene'],ci); target_dev=D.H.todev(target,dev)
 model=D.H.make_encoder(dev); base,literals=D.depthsplat_contracts(model)
 fixed=tuple(c for c in base if c.module_path!=DEV['module']); removed=tuple(c for c in base if c.module_path==DEV['module'])
 if len(removed)!=1: raise RuntimeError('expected one live contract at declared target boundary')
 def infer(batch):
  with torch.inference_mode(): return model(D.H.todev(batch,dev),global_step=0,deterministic=True,scene_names=[DEV['scene']])
 ref=infer(context)
 with torch.inference_mode(): ref_rgb=D.Q.render_gaussians(ref['gaussians'],target_dev,render_chunk=3)
 backend=D.A.load_backend('depthsplat')[2]; ref_span=D.A.inverse_span(context); rows={}; certs={}
 for ch in channels:
  for k in DEV['exponents']:
   label=f'ch{ch}|L^{k}'; contracts=fixed+(contract(ch,k),); plan=D.synthesize_plan(contracts,literals,source=f'DepthSplat joint-input dev {label}'); state={'a':1.}; installed=D.install_repair(model,plan,lambda:state['a']); tracer=D.ContractPortTracer(model,contracts).install()
   try:
    tref,obs,order,endpoints,ratios=D.A.capture_suite(model,tracer,D.H,backend,context,DEV['scene'],dev,DEV['scales'],state=state); audit=D.A.summarize(D.fit_contract_ports(endpoints,order,tref,obs),.05)
    state['a']=1.; native=infer(context)
    with torch.inference_mode(): native_rgb=D.Q.render_gaussians(native['gaussians'],target_dev,render_chunk=3)
    nid={'depth':D.max_abs(native['depths'],ref['depths']),'means':D.max_abs(native['gaussians'].means,ref['gaussians'].means),'cov':D.max_abs(native['gaussians'].covariances,ref['gaussians'].covariances),'opacity':D.max_abs(native['gaussians'].opacities,ref['gaussians'].opacities),'rgb':D.max_abs(native_rgb,ref_rgb)}
    boundary={}
    for s in DEV['scales']:
     sc=D.H.transform(context,s); st=D.H.transform(target,s); state['a']=D.A.inverse_span(sc)/ref_span; pred=infer(sc)
     with torch.inference_mode(): rgb=D.Q.render_gaussians(pred['gaussians'],D.H.todev(st,dev),render_chunk=3)
     boundary[str(s)]={'rgb_mae':D.rgb_mae(rgb,ref_rgb),'depth':D.rel_l2(pred['depths']/s,ref['depths']),'means':D.rel_l2(pred['gaussians'].means/s,ref['gaussians'].means),'cov':D.rel_l2(pred['gaussians'].covariances/(s*s),ref['gaussians'].covariances)}
   finally: tracer.close(); installed.close()
   mx=max(z['rgb_mae'] for z in boundary.values()); native_exact=all(v==0 for v in nid.values()); cert=D.certify_repair_candidate(native_identity=native_exact,typed_closure=audit['failed_typed_ports']==0,boundary_checks=(D.BoundaryLawCheck('rendered_RGB_L0',mx<DEV['rgb_gate'],mx,DEV['rgb_gate']),)); certs[label]=cert; rows[label]={'channel':ch,'hypothesized_exponent':k,'typed_reaudit':audit,'native_identity':nid,'unit_ratios':ratios,'boundary':boundary,'certificate':cert.to_dict()}; print(json.dumps({'candidate':label,'accepted':cert.accepted,'typed_failures':audit['failed_typed_ports'],'max_rgb':mx},sort_keys=True),flush=True)
 sel=D.select_unique_hypothesis(certs); payload={'metadata':{'role':'development study; not prospective','chunk':DEV['chunk'],'scene':DEV['scene'],'declared_method_boundary':DEV['module'],'candidate_generator':str(GEN.relative_to(ROOT)),'candidate_generator_metadata':gen['metadata'],'anomaly':gen['anomaly'],'candidate_exponents':DEV['exponents'],'target_live_contract_rule_read_for_search':False,'other_semantic_contracts_fixed':True,'claim_boundary':'joint input-channel and L^k synthesis inside a declared learned input boundary'},'generated_candidate_channels':channels,'generator_channel_orbits':gen['channel_orbits'],'candidate_count':len(rows),'selection':sel.to_dict(),'candidates':rows}; OUT.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps({'result':str(OUT),'selection':sel.to_dict()},indent=2)); raise SystemExit(0 if sel.unique else 1)
if __name__=='__main__': main()

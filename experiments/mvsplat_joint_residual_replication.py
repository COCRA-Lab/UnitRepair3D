#!/usr/bin/env python3
"""Prospective MVSplat paired residual-interface synthesis replication runner.

This executable reads only the answer-free execution protocol. It never reads
the separate expected-result preregistration. Input/output candidates are
produced in isolated subprocesses from a broad learned scope. The evaluator
searches the complete generated location grid crossed with a shared integer
physical exponent under the residual-interface relation k_input == k_output.
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, tempfile
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
PROTOCOL=ROOT/'experiments/mvsplat_joint_residual_replication_protocol.json'
LOCKED_PROTOCOL_SHA='1d6e07a8b7adf94efd4ec45b8047856fefa739146251639b9d7f079bf0ea62bc'
OUT_DIR=ROOT/'results/mvsplat_joint_residual_replication'
import mvsplat_joint_residual_interface_synthesis as J

def sha256(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,required=True); ap.add_argument('--device',default='cuda:0'); a=ap.parse_args()
 if sha256(PROTOCOL)!=LOCKED_PROTOCOL_SHA: raise RuntimeError('execution protocol changed after freeze')
 pre=json.load(open(PROTOCOL)); scenes=pre['data']['scenes']
 if not 0<=a.scene_index<len(scenes): raise ValueError(a.scene_index)
 row=scenes[a.scene_index]; in_gen=ROOT/pre['input_candidate_generator']['path']; out_gen=ROOT/pre['output_candidate_generator']['path']
 if sha256(in_gen)!=pre['input_candidate_generator']['sha256']: raise RuntimeError('input generator changed after freeze')
 if sha256(out_gen)!=pre['output_candidate_generator']['sha256']: raise RuntimeError('output generator changed after freeze')
 ck=ROOT/pre['model']['checkpoint']
 if sha256(ck)!=pre['model']['checkpoint_sha256']: raise RuntimeError('checkpoint hash changed')
 # This runner intentionally has no path/reference to the separate expected-result preregistration.
 dev=torch.device(a.device); torch.cuda.set_device(dev); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 with tempfile.TemporaryDirectory(prefix=f'ur3d_mvs_residual_rep{a.scene_index}_') as td:
  td=Path(td); ip=td/'input.json'; op=td/'output.json'; gs=[str(x) for x in pre['input_candidate_generator']['generator_scales']]
  subprocess.run([sys.executable,str(in_gen),'--chunk',row['chunk'],'--scene',row['scene'],'--scope-prefix',pre['declared_broad_learned_scope'],'--scales',*gs,'--device',a.device,'--out',str(ip)],check=True)
  subprocess.run([sys.executable,str(out_gen),'--chunk',row['chunk'],'--scene',row['scene'],'--scope-prefix',pre['declared_broad_learned_scope'],'--scales',*[str(x) for x in pre['output_candidate_generator']['generator_scales']],'--device',a.device,'--out',str(op)],check=True)
  ig=json.load(open(ip)); og=json.load(open(op))
 for key in ('imports_unitrepair_contracts','reads_semantic_spec','reads_expected_input_module','reads_expected_input_channel','reads_expected_exponent','reads_repair_group','reads_expected_closure'):
  if ig['metadata'].get(key,False): raise RuntimeError(f'input-generator answer leak: {key}')
 for key in ('imports_unitrepair_contracts','reads_semantic_spec','reads_expected_output_module','reads_expected_output_channel','reads_expected_exponent'):
  if og['metadata'].get(key,False): raise RuntimeError(f'output-generator answer leak: {key}')
 forbidden=sorted(m for m in sys.modules if 'reconstruction_contracts' in m or 'mvsplat_port_location_heldout' in m or 'contract_hypothesis' in m)
 if forbidden: raise RuntimeError(f'semantic-answer module loaded: {forbidden}')
 input_module=ig['selected_interface']['module_path']; input_channels=[int(x) for x in ig['generated_candidate_channels']]; output_locations=[(f['module_path'],int(ch)) for f in og['candidate_frontiers'] for ch in f['candidate_channels']]
 if not input_channels or not output_locations: raise RuntimeError('candidate generator produced an empty grid')
 ex=J.load_examples(row['chunk'])[row['scene']]; context=J.make_context(ex,row['scene']); ci=[int(x) for x in context['index'][0].tolist()]; target=J.make_target(ex,row['scene'],ci)
 model=J.H.make_encoder(dev,2)
 def infer(c):
  dump={}
  with torch.inference_mode(): g=model(J.H.todev(c,dev),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[row['scene']])
  return g,dump['depth']
 ref_g,ref_d=infer(context)
 with torch.inference_mode(): ref_rgb=J.MR.render_all(ref_g,target,dev,render_chunk=3)
 refspan=J.inverse_span(context); fixed=pre['fixed_non_target_carriers'][0]
 literal=J.FunctionLiteralContract(name=fixed['name'],module=fixed['module'],function=fixed['function'],kwarg_name=fixed['kwarg_name'],exponent=int(fixed['physical_exponent']),default_value=float(fixed['reference_value']),trace_nodes=('fixed_non_target_projective_literal',))
 scales=[float(x) for x in pre['certificate']['unit_scales']]; gates=pre['certificate']['boundary_gates']; thr=float(pre['certificate']['typed_semantic_gap_lt']); ks=[int(x) for x in pre['synthesis_template']['candidate_exponents']]
 candidates={}; certs={}
 for ich in input_channels:
  for omod,och in output_locations:
   for k in ks:
    label=f'in:{input_module}:ch{ich}|out:{omod}:ch{och}|L^{k}'; contracts=(J.input_contract(input_module,ich,k),J.output_contract(omod,och,k)); plan=J.synthesize_plan(contracts,(literal,),source=f'prospective answer-free residual synthesis {label}'); state={'a':1.0}; installed=J.install_repair(model,plan,lambda:state['a']); tracer=J.ContractPortTracer(model,contracts).install()
    try:
     state['a']=1.; tracer.clear(); ng,nd=infer(context); tref=tracer.snapshot(); order=tracer.execution_order(); endpoints=dict(tracer.endpoints)
     with torch.inference_mode(): nrgb=J.MR.render_all(ng,target,dev,render_chunk=3)
     native={'depth':J.max_abs(nd,ref_d),'means':J.max_abs(ng.means,ref_g.means),'cov':J.max_abs(ng.covariances,ref_g.covariances),'opacity':J.max_abs(ng.opacities,ref_g.opacities),'rgb':J.max_abs(nrgb,ref_rgb)}; obs=[]; boundary={}; ratios={'1.0':1.0}
     for s in scales:
      sc=J.transform(context,s); st=J.transform(target,s); state['a']=J.inverse_span(sc)/refspan; ratios[str(s)]=state['a']; tracer.clear(); g,d=infer(sc); snap=tracer.snapshot()
      if tracer.execution_order()!=order or set(tracer.endpoints)!=set(endpoints): raise RuntimeError('candidate typed-trace topology changed')
      obs.append((s,snap))
      with torch.inference_mode(): rgb=J.MR.render_all(g,st,dev,render_chunk=3)
      boundary[str(s)]={'rgb_mae':J.rgb_mae(rgb,ref_rgb),'depth':J.rel_l2(d/s,ref_d),'means':J.rel_l2(g.means/s,ref_g.means),'cov':J.rel_l2(g.covariances/(s*s),ref_g.covariances)}
     audit=J.summary(J.fit_contract_ports(endpoints,order,tref,obs),thr)
    finally:
     tracer.close(); installed.close()
    mx={q:max(z[q] for z in boundary.values()) for q in ('rgb_mae','depth','means','cov')}; native_exact=all(v==0. for v in native.values()); cert=J.certify_repair_candidate(native_identity=native_exact,typed_closure=audit['failed_typed_ports']==0,boundary_checks=(J.BoundaryLawCheck('rendered_RGB_L0',mx['rgb_mae']<float(gates['rendered_rgb_mae_lt']),mx['rgb_mae'],float(gates['rendered_rgb_mae_lt'])),J.BoundaryLawCheck('depth_L1',mx['depth']<float(gates['depth_rel_l2_lt']),mx['depth'],float(gates['depth_rel_l2_lt'])),J.BoundaryLawCheck('Gaussian_means_L1',mx['means']<float(gates['gaussian_means_rel_l2_lt']),mx['means'],float(gates['gaussian_means_rel_l2_lt'])),J.BoundaryLawCheck('Gaussian_covariance_L2',mx['cov']<float(gates['gaussian_covariance_rel_l2_lt']),mx['cov'],float(gates['gaussian_covariance_rel_l2_lt'])))); certs[label]=cert; candidates[label]={'input_module':input_module,'input_channel':ich,'output_module':omod,'output_channel':och,'shared_hypothesized_exponent':k,'residual_template_relation':pre['synthesis_template']['structural_relation'],'native_identity':native,'unit_ratios':ratios,'typed_reaudit':audit,'boundary':boundary,'certificate':cert.to_dict()}; print(json.dumps({'scene_index':a.scene_index,'candidate':label,'accepted':cert.accepted,'typed_failures':audit['failed_typed_ports'],'maxima':mx},sort_keys=True),flush=True)
 selection=J.select_unique_hypothesis(certs); payload={'metadata':{'protocol':str(PROTOCOL.relative_to(ROOT)),'protocol_sha256':LOCKED_PROTOCOL_SHA,'scene_index':a.scene_index,'chunk':row['chunk'],'scene':row['scene'],'context_indices':ci,'target_indices':[int(x) for x in target['index'].reshape(-1).tolist()],'declared_broad_learned_scope':pre['declared_broad_learned_scope'],'input_generator_metadata':ig['metadata'],'output_generator_metadata':og['metadata'],'learned_target_contract_spec_read':False,'source_repair_group_read':False,'expected_closure_read':False,'expected_result_preregistration_read':False,'expected_input_location_read':False,'expected_output_location_read':False,'expected_exponent_read':False,'fixed_non_target_carriers':pre['fixed_non_target_carriers'],'claim_boundary':pre['claim_boundary']},'generated_input_interface':ig['selected_interface'],'generated_input_channels':input_channels,'generated_output_frontiers':og['candidate_frontiers'],'candidate_exponents':ks,'candidate_count':len(candidates),'selection':selection.to_dict(),'candidates':candidates}
 OUT_DIR.mkdir(parents=True,exist_ok=True); out=OUT_DIR/f'scene{a.scene_index}.json'; out.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps({'result':str(out),'candidate_count':len(candidates),'selection':selection.to_dict()},indent=2),flush=True); raise SystemExit(0 if selection.unique else 1)
if __name__=='__main__': main()

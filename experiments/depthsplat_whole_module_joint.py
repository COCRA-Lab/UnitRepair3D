#!/usr/bin/env python3
"""Prospective whole-model module -> channel -> L^k synthesis for DepthSplat."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from src.contract_spec import compile_contract_spec
from src.repair_validation import BoundaryLawCheck,certify_repair_candidate,select_unique_hypothesis
from src.unit_repair import ChannelRule,ModuleContract,TensorPort,install_repair,synthesize_plan
import run_depthsplat_gcg as H
import depthsplat_answer_free_support as S
P=ROOT/'experiments/depthsplat_whole_module_joint_protocol.json';LOCK='b1d171f910a09c1090eddb7a15334c020a20b106bb038f01ab9c393359939e5c';OUT=ROOT/'results/depthsplat_whole_module_joint'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mk(module,port,ch,k):
 r=ChannelRule(exponent=k,start=ch,stop=ch+1,channel_dim=1,label=f'runtime ch{ch}:L^{k}');tp=TensorPort(arg_index=int(port[3:]),rules=(r,)) if port.startswith('arg') else TensorPort(kwarg_name=port[3:],rules=(r,))
 return ModuleContract(name=f'runtime {module} ch{ch}:L^{k}',module_path=module,input_ports=(tp,),trace_nodes=(f'whole:{module}:{ch}',),repair_group='whole_runtime_candidate')
def run(si,device):
 if sha(P)!=LOCK:raise RuntimeError('protocol changed')
 pre=json.load(open(P));
 for a,b in [('whole_model_candidate_generator','whole_model_candidate_generator_sha256'),('development_ranking_rule','development_ranking_rule_sha256'),('fixed_surrounding_contract_spec','fixed_surrounding_contract_spec_sha256')]:
  if sha(ROOT/pre[a])!=pre[b]:raise RuntimeError(f'hash changed: {a}')
 spec=pre['scenes'][si];dev=torch.device(device);torch.cuda.set_device(dev);torch.manual_seed(0);torch.set_float32_matmul_precision('high')
 with tempfile.TemporaryDirectory(prefix=f'ur3d_whole_{si}_') as td:
  op=Path(td)/'scan.json';subprocess.run([sys.executable,str(ROOT/pre['whole_model_candidate_generator']),'--model','depthsplat','--chunk',spec['chunk'],'--scene',spec['scene'],'--scales',*[str(x) for x in pre['candidate_generator_scales']],'--top',str(pre['candidate_generator_top_modules']),'--device',device,'--out',str(op)],check=True);scan=json.load(open(op))
 meta=scan['metadata'];leak=('imports_unitrepair_contracts','reads_semantic_spec','reads_expected_module','reads_expected_channel','reads_expected_exponent')
 if any(meta.get(k) for k in leak) or meta.get('module_score_uses_l0_residual') is not False:raise RuntimeError('scanner semantic/ranking leak')
 ranked=scan['ranked_candidates'];positive=[r for r in ranked if r['anomaly']['boundary_anomaly_score']>0]
 if len(ranked)!=pre['candidate_generator_top_modules'] or len(positive)!=len(ranked):raise RuntimeError('top-K not fully positive')
 loc=[]
 for rank,row in enumerate(positive,1):
  c=row['anomaly']['center_channel'];C=row['channels']
  for ch in sorted(x for x in {c-1,c,c+1} if 0<=x<C):loc.append({'module_rank':rank,'module_path':row['module_path'],'input_port':row['input_port'],'channel':ch,'center_channel':c,'module_score':row['anomaly']['boundary_anomaly_score']})
 if any('reconstruction_contracts' in n or 'depthsplat_port_location' in n for n in sys.modules):raise RuntimeError('target semantic helper loaded')
 fx=compile_contract_spec(ROOT/pre['fixed_surrounding_contract_spec']);fixed=tuple(fx.module_contracts);literals=tuple(fx.literal_contracts)
 ex=S.load_example(spec['chunk'],spec['scene']);ctx=S.make_context(ex,spec['scene']);ci=[int(x) for x in ctx['index'][0].tolist()];tgt=S.make_target(ex,spec['scene'],ci);model=H.make_encoder(dev)
 def infer(x):
  with torch.inference_mode():return model(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[spec['scene']])
 ref=infer(ctx);ref_rgb=S.render(ref['gaussians'],tgt,dev);scales=[float(x) for x in pre['unit_scales']];gap=pre['boundary_thresholds']['typed_gap_lt'];gate=pre['boundary_thresholds']['rendered_rgb_mae_lt'];rs=S.span(ctx);rows={};certs={}
 for L in loc:
  for k0 in pre['candidate_exponents']:
   k=int(k0);label=f"{L['module_path']}|{L['input_port']}|ch{L['channel']}|L^{k}";cons=fixed+(mk(L['module_path'],L['input_port'],L['channel'],k),);plan=synthesize_plan(cons,literals,source=f'whole-model scene{si} {label}');state={'a':1.};ins=install_repair(model,plan,lambda:state['a'])
   try:
    ta,rat=S.typed_audit(model,cons,infer,ctx,scales,state,gap);state['a']=1.;nat=infer(ctx);nrgb=S.render(nat['gaussians'],tgt,dev);nid={'depths':S.max_abs(nat['depths'],ref['depths']),'rgb':S.max_abs(nrgb,ref_rgb),**{f'g_{a}':b for a,b in S.gaussian_diffs(nat['gaussians'],ref['gaussians']).items()}};bd={}
    for s in scales:
     sc=H.transform(ctx,s);st=H.transform(tgt,s);state['a']=S.span(sc)/rs;p=infer(sc);im=S.render(p['gaussians'],st,dev);bd[str(s)]={'rgb_mae':S.rgb_mae(im,ref_rgb),'depth':S.rel_l2(p['depths']/s,ref['depths']),'means':S.rel_l2(p['gaussians'].means/s,ref['gaussians'].means),'cov':S.rel_l2(p['gaussians'].covariances/(s*s),ref['gaussians'].covariances)}
   finally:ins.close()
   mx=max(v['rgb_mae'] for v in bd.values());ce=certify_repair_candidate(native_identity=all(v==0 for v in nid.values()),typed_closure=ta['failed_typed_ports']==0,boundary_checks=(BoundaryLawCheck('rendered_RGB_L0',mx<gate,mx,gate),));certs[label]=ce;rows[label]={**L,'hypothesized_exponent':k,'typed_reaudit':ta,'unit_ratios':rat,'native_identity':nid,'boundary':bd,'certificate':ce.to_dict()};print(json.dumps({'scene':si,'candidate':label,'accepted':ce.accepted,'typed_failures':ta['failed_typed_ports'],'max_rgb':mx},sort_keys=True),flush=True)
 sel=select_unique_hypothesis(certs);out={'metadata':{'protocol':str(P.relative_to(ROOT)),'protocol_sha256':LOCK,'scene_index':si,'chunk':spec['chunk'],'scene':spec['scene'],'context_indices':ci,'target_indices':[int(x) for x in tgt['index'][0].tolist()],'candidate_generator_isolated_subprocess':True,'candidate_generator_metadata':meta,'expected_target_visible_to_runner':False,'full_target_semantic_contract_loaded':False,'claim_boundary':pre['claim_boundary']},'whole_model_ranked_candidates':positive,'generated_candidate_locations':loc,'candidate_exponents':pre['candidate_exponents'],'candidate_count':len(rows),'selection':sel.to_dict(),'candidates':rows};OUT.mkdir(parents=True,exist_ok=True);path=OUT/f'scene{si}.json';path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'result':str(path),'selection':sel.to_dict(),'candidate_count':len(rows)},indent=2));return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scene-index',type=int,choices=range(4),required=True);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 x=run(a.scene_index,a.device);raise SystemExit(0 if x['selection']['unique'] else 1)
if __name__=='__main__':main()

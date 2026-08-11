#!/usr/bin/env python3
"""Answer-free direct-child output-frontier generator for a declared MVSplat learned scope."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import untyped_interface_scan as U
from src.unit_trace import expected_exponent_gap,fit_length_exponent

def first_tensor(o):
 if torch.is_tensor(o): return o
 if isinstance(o,(list,tuple)):
  for x in o:
   t=first_tensor(x)
   if t is not None:return t
 if isinstance(o,dict):
  for x in o.values():
   t=first_tensor(x)
   if t is not None:return t
 return None

def sample(x,c,n=512):
 y=x[:,c:c+1].detach().float().reshape(-1).cpu()
 if y.numel()<=n:return y
 return y[torch.linspace(0,y.numel()-1,n,dtype=torch.float64).long()]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--chunk',required=True); ap.add_argument('--scene',required=True); ap.add_argument('--scope-prefix',required=True); ap.add_argument('--scales',type=float,nargs='+',required=True); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--max-output-channels',type=int,default=16); ap.add_argument('--out',required=True); a=ap.parse_args()
 dev=torch.device(a.device); torch.cuda.set_device(dev); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 H,scene,context,model,infer=U.load_backend('mvsplat',dev,a.chunk,a.scene); caps={}; order=[]; hs=[]; prefix=a.scope_prefix+'.'; target_dots=a.scope_prefix.count('.')+1
 for name,m in model.named_modules():
  if not name.startswith(prefix) or name.count('.')!=target_dots: continue
  def mk(path):
   def hook(_m,_i,out):
    if path in caps:return
    t=first_tensor(out)
    if t is None or t.ndim<2:return
    C=int(t.shape[1])
    if C<2 or C>int(a.max_output_channels) or t.numel()//C<16:return
    caps[path]={'shape':list(t.shape),'channels':[sample(t,c) for c in range(C)]}; order.append(path)
   return hook
  hs.append(m.register_forward_hook(mk(name)))
 try:
  caps={}; order=[]; infer(context); ref=caps; reforder=list(order); obs=[]
  for s in a.scales:
   caps={}; order=[]; infer(H.transform(context,float(s))); obs.append((float(s),caps))
 finally:
  for h in hs:h.remove()
 rows=[]
 for ei,path in enumerate(reforder):
  r=ref[path]
  if any(path not in c or c[path]['shape']!=r['shape'] for _,c in obs):continue
  cr=[]
  for ch,base in enumerate(r['channels']):
   oo=[(s,c[path]['channels'][ch]) for s,c in obs]; fit=fit_length_exponent(base,oo); cr.append({'channel':ch,'best_fit_exponent':int(fit.exponent),'best_fit_gap':float(fit.aggregate_gap),'fit_margin':float(fit.margin),'l0_gap':float(expected_exponent_gap(base,oo,0))})
  l0=[x for x in cr if x['best_fit_exponent']==0 and x['best_fit_gap']<.10 and x['fit_margin']>.15]; ranked=sorted(cr,key=lambda x:(-x['l0_gap'],x['channel'])); center=ranked[0]; score=float(center['l0_gap'])*len(l0)/len(cr) if l0 and center['l0_gap']>.25 else 0.
  rows.append({'execution_index':ei,'module_path':path,'shape':r['shape'],'channel_orbits':cr,'reliable_l0_channels':[x['channel'] for x in l0],'anomaly_channel':int(center['channel']),'anomaly_l0_gap':float(center['l0_gap']),'score':score})
 ranked=sorted(rows,key=lambda r:(r['execution_index'],r['module_path']))
 # Candidate generation is deliberately structural: every compact direct-child
 # tensor head in the declared learned scope is retained, with every channel.
 # Orbit statistics are reported for diagnosis but do not choose the location.
 frontiers=[{'module_path':r['module_path'],'candidate_channels':list(range(len(r['channel_orbits']))),'anomaly_channel':r['anomaly_channel'],'anomaly_l0_gap':r['anomaly_l0_gap']} for r in ranked]
 out={'metadata':{'model':'MVSplat released DL3DV checkpoint','chunk':a.chunk,'scene':scene,'declared_scope_prefix':a.scope_prefix,'scales':[float(x) for x in a.scales],'direct_children_only':True,'compact_head_channel_range':[2,int(a.max_output_channels)],'imports_unitrepair_contracts':False,'reads_semantic_spec':False,'reads_expected_output_module':False,'reads_expected_output_channel':False,'reads_expected_exponent':False,'orbit_statistics_select_location':False,'selection_role':'structural output-frontier candidate generation only'},'ranked_output_frontiers':ranked,'candidate_frontiers':frontiers}
 p=Path(a.out); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({'out':str(p),'candidate_frontiers':out['candidate_frontiers']},indent=2),flush=True)
if __name__=='__main__':main()

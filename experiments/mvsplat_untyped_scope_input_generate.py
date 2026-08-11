#!/usr/bin/env python3
"""Answer-free MVSplat mixed-input generator inside a declared learned scope.

Only direct child modules of the supplied broad scope are observed. The
generator does not receive an expected module/channel/exponent or semantic spec.
It ranks software-interface inputs by a generic mixed-dimensional orbit score
and emits immediate siblings around every reliable nonzero channel of the top
interface. Candidate generation is not semantic typing.
"""
from __future__ import annotations
import argparse,json,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import untyped_interface_scan as U
from src.unit_trace import expected_exponent_gap,fit_length_exponent

def first_tensor(args,kwargs):
 for i,x in enumerate(args):
  if torch.is_tensor(x): return f'arg{i}',x
 for k,x in kwargs.items():
  if torch.is_tensor(x): return f'kw:{k}',x
 return None,None

def sample_channel(x,c,n=512):
 dim=1 if x.ndim>=2 else 0; sl=[slice(None)]*x.ndim; sl[dim]=slice(c,c+1); y=x[tuple(sl)].detach().float().reshape(-1).cpu()
 if y.numel()<=n:return y
 return y[torch.linspace(0,y.numel()-1,n,dtype=torch.float64).long()]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--chunk',required=True); ap.add_argument('--scene',required=True); ap.add_argument('--scope-prefix',required=True); ap.add_argument('--scales',type=float,nargs='+',required=True); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--out',required=True); a=ap.parse_args()
 dev=torch.device(a.device); torch.cuda.set_device(dev); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
 H,scene,context,model,infer=U.load_backend('mvsplat',dev,a.chunk,a.scene); scope=model.get_submodule(a.scope_prefix); caps={}; order=[]; handles=[]
 for child_name,m in scope.named_children():
  path=a.scope_prefix+'.'+child_name
  def mk(p):
   def hook(_m,args,kwargs):
    if p in caps:return
    port,x=first_tensor(args,kwargs)
    if x is None or x.ndim<2:return
    C=int(x.shape[1])
    if C<2 or C>512 or x.numel()//C<16:return
    caps[p]={'port':port,'shape':list(x.shape),'channels':[sample_channel(x,c) for c in range(C)]}; order.append(p)
   return hook
  try: handles.append(m.register_forward_pre_hook(mk(path),with_kwargs=True))
  except TypeError:
   def old_hook(_m,args,p=path): return mk(p)(_m,args,{})
   handles.append(m.register_forward_pre_hook(old_hook))
 try:
  caps={}; order=[]; infer(context); ref=caps; reforder=list(order); observations=[]
  for s in a.scales:
   caps={}; order=[]; infer(H.transform(context,float(s))); observations.append((float(s),caps))
 finally:
  for h in handles:h.remove()
 rows=[]
 for ei,path in enumerate(reforder):
  r=ref[path]
  if any(path not in cap or cap[path]['shape']!=r['shape'] for _,cap in observations):continue
  cr=[]
  for ch,base in enumerate(r['channels']):
   obs=[(s,cap[path]['channels'][ch]) for s,cap in observations]; fit=fit_length_exponent(base,obs); cr.append({'channel':ch,'best_fit_exponent':int(fit.exponent),'best_fit_gap':float(fit.aggregate_gap),'fit_margin':float(fit.margin),'l0_gap':float(expected_exponent_gap(base,obs,0))})
  reliable=[x for x in cr if x['best_fit_gap']<.10 and x['fit_margin']>.15]; counts=Counter(x['best_fit_exponent'] for x in reliable); nonzero=[x for x in reliable if x['best_fit_exponent']!=0]; clean_l0=counts.get(0,0); score=0.
  if nonzero and clean_l0:
   score=sum(x['fit_margin'] for x in nonzero)/len(nonzero); score*=min(1.,clean_l0/max(1,len(cr)/4)); score/=max(1.,len(nonzero)/4)
  rows.append({'execution_index':ei,'module_path':path,'input_port':r['port'],'shape':r['shape'],'channel_orbits':cr,'reliable_nonzero_channels':nonzero,'mixed_dimension_score':score})
 ranked=sorted(rows,key=lambda x:(-x['mixed_dimension_score'],x['execution_index'],x['module_path']))
 if not ranked or ranked[0]['mixed_dimension_score']<=0: raise RuntimeError('no mixed-dimensional direct-child input frontier generated')
 top=ranked[0]; chans=set()
 for x in top['reliable_nonzero_channels']:
  c=int(x['channel']); chans.update(z for z in (c-1,c,c+1) if 0<=z<len(top['channel_orbits']))
 out={'metadata':{'model':'MVSplat released DL3DV checkpoint','chunk':a.chunk,'scene':scene,'declared_scope_prefix':a.scope_prefix,'scales':[float(x) for x in a.scales],'direct_children_only':True,'imports_unitrepair_contracts':False,'reads_semantic_spec':False,'reads_expected_input_module':False,'reads_expected_input_channel':False,'reads_expected_exponent':False,'reads_repair_group':False,'reads_expected_closure':False,'selection_role':'input-interface and sibling-channel candidate generation only'},'ranked_interfaces':ranked,'selected_interface':{'module_path':top['module_path'],'input_port':top['input_port'],'shape':top['shape'],'mixed_dimension_score':top['mixed_dimension_score'],'reliable_nonzero_channels':top['reliable_nonzero_channels']},'generated_candidate_channels':sorted(chans)}
 p=Path(a.out); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({'out':str(p),'module_path':top['module_path'],'candidate_channels':sorted(chans),'score':top['mixed_dimension_score']},indent=2),flush=True)
if __name__=='__main__':main()

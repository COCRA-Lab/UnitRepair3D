#!/usr/bin/env python3
"""Executable repair-group / closure-set hypotheses on frozen real checkpoints.

Protocol: experiments/repair_group_hypothesis_prereg.json.
Semantic types and locations are fixed. Every candidate installs only a subset
of learned interface contracts, while the re-audit always traces the *full*
correct semantic contract set. This prevents omitted ports from disappearing
from the audit. Dimensionful projective literals remain enabled for all
candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
PREREG=ROOT/'experiments'/'repair_group_hypothesis_prereg.json'
LOCKED='6bdbbac48fac528813862bcad1a82828ed39429af7246010b35572a9bb286d89'
OUT=ROOT/'results'


def sha256(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def rel_l2(a,b):
    n=torch.linalg.vector_norm((a.float()-b.float()).reshape(-1)); d=torch.linalg.vector_norm(b.float().reshape(-1)).clamp_min(1e-12)
    return float((n/d).item())


def max_abs(a,b): return float((a.float()-b.float()).abs().max().item())
def rgb_mae(a,b): return float((a.clamp(0,1)-b.clamp(0,1)).abs().mean().item())
def native_zero(x): return all(float(v)==0.0 for v in x.values())


def run_mvsplat(pre,device, *, cfg_override=None, output_path=None):
    sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments'))
    import audit_compile_trace as A
    import mvsplat_21scene_unit_gcg as R
    import mvsplat_dimensional_render_all as MR
    import run_mvsplat_gcg as H
    from src.contract_trace import ContractPortTracer,fit_contract_ports
    from src.reconstruction_contracts import mvsplat_contracts,plan_to_dict
    from src.repair_validation import BoundaryLawCheck,certify_repair_candidate,select_minimal_closure,select_unique_hypothesis
    from src.unit_repair import install_repair,synthesize_plan

    cfg=pre['mvsplat_interface_grouping'] if cfg_override is None else cfg_override; scene=cfg['scene']['scene']; chunk=cfg['scene']['chunk']; scales=[float(x) for x in pre['common']['unit_scales']]
    ex=R.load_chunk_examples(chunk); context=R.make_context(ex[scene],scene); ci=[int(x) for x in context['index'][0].tolist()]; target=R.make_target(ex[scene],scene,ci)
    model=H.make_encoder(device,2); contracts,literals=mvsplat_contracts(model)
    by_name={c.name:c for c in contracts}; expected_names=set(cfg['source_contracts'])
    if set(by_name)!=expected_names: raise RuntimeError((set(by_name),expected_names))
    def infer(c):
        dump={}
        with torch.inference_mode(): g=model(R.to_device(c,device),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene])
        return g,dump['depth']
    ref_g,ref_d=infer(context)
    with torch.inference_mode(): ref_rgb=MR.render_all(ref_g,target,device,render_chunk=3)
    infer_backend=A.load_backend('mvsplat')[2]; b=cfg['boundary_thresholds']; candidates={}; certs={}
    for cand in cfg['candidate_closures']:
        label=cand['label']; members=set(cand['members']); selected=tuple(by_name[n] for n in cand['members'])
        plan=synthesize_plan(selected,literals,source=f'MVSplat closure hypothesis {label}')
        state={'a':1.0}; installed=install_repair(model,plan,lambda:state['a']); tracer=ContractPortTracer(model,contracts).install()
        try:
            tref,obs,order,endpoints,ratios=A.capture_suite(model,tracer,H,infer_backend,context,scene,device,scales,state=state)
            rows=fit_contract_ports(endpoints,order,tref,obs); reaudit=A.summarize(rows,0.05)
            state['a']=1.0; ng,nd=infer(context)
            with torch.inference_mode(): nrgb=MR.render_all(ng,target,device,render_chunk=3)
            native={'depth_max_abs':max_abs(nd,ref_d),'means_max_abs':max_abs(ng.means,ref_g.means),'covariances_max_abs':max_abs(ng.covariances,ref_g.covariances),'opacities_max_abs':max_abs(ng.opacities,ref_g.opacities),'rgb_max_abs':max_abs(nrgb,ref_rgb)}
            boundary={}
            for s in scales:
                sc,st=R.transform(context,s),R.transform(target,s); state['a']=A.inverse_span(sc)/A.inverse_span(context); g,d=infer(sc)
                with torch.inference_mode(): rgb=MR.render_all(g,st,device,render_chunk=3)
                boundary[str(s)]={'rgb_mae':rgb_mae(rgb,ref_rgb),'depth_rel_l2_after_undo':rel_l2(d/s,ref_d),'means_rel_l2_after_undo':rel_l2(g.means/s,ref_g.means),'cov_rel_l2_after_undo':rel_l2(g.covariances/(s*s),ref_g.covariances)}
        finally: tracer.close(); installed.close()
        mx={k:max(v[k] for v in boundary.values()) for k in ('rgb_mae','depth_rel_l2_after_undo','means_rel_l2_after_undo','cov_rel_l2_after_undo')}
        cert=certify_repair_candidate(native_identity=native_zero(native),typed_closure=reaudit['failed_typed_ports']==0,boundary_checks=(
            BoundaryLawCheck('rendered_RGB_L0',mx['rgb_mae']<b['rendered_rgb_mae_lt'],mx['rgb_mae'],b['rendered_rgb_mae_lt']),
            BoundaryLawCheck('depth_L1',mx['depth_rel_l2_after_undo']<b['depth_rel_l2_after_undo_lt'],mx['depth_rel_l2_after_undo'],b['depth_rel_l2_after_undo_lt']),
            BoundaryLawCheck('Gaussian_means_L1',mx['means_rel_l2_after_undo']<b['means_rel_l2_after_undo_lt'],mx['means_rel_l2_after_undo'],b['means_rel_l2_after_undo_lt']),
            BoundaryLawCheck('Gaussian_covariance_L2',mx['cov_rel_l2_after_undo']<b['covariance_rel_l2_after_undo_lt'],mx['cov_rel_l2_after_undo'],b['covariance_rel_l2_after_undo_lt']),))
        certs[label]=cert; candidates[label]={'members':sorted(members),'plan':plan_to_dict(plan),'full_contract_reaudit':reaudit,'native_identity':native,'boundary':boundary,'maxima':mx,'certificate':cert.to_dict()}
        print(json.dumps({'model':'mvsplat','candidate':label,'accepted':cert.accepted,'failed_typed_ports':reaudit['failed_typed_ports'],'maxima':mx,'reasons':list(cert.rejection_reasons)},sort_keys=True),flush=True)
    sel=select_unique_hypothesis(certs)
    closure_certs={frozenset(cand['members']):certs[cand['label']] for cand in cfg['candidate_closures']}
    closure_sel=select_minimal_closure(closure_certs)
    expected=cfg['expected_unique_candidate']; expected_members=tuple(sorted(next(c['members'] for c in cfg['candidate_closures'] if c['label']==expected)))
    ok=sel.unique and sel.selected_label==expected and closure_sel.unique_minimal and closure_sel.selected_closure==expected_members
    payload={'metadata':{'preregistration':str(PREREG.relative_to(ROOT)),'preregistration_sha256':sha256(PREREG),'scene':scene,'chunk':chunk,'context_indices':ci,'target_indices':[int(x) for x in target['index'][0].tolist()],'scales':scales,'full_contract_reaudit':True},'selection':sel.to_dict(),'closure_selection':closure_sel.to_dict(),'expected_unique_candidate':expected,'recovered_expected_closure':ok,'candidates':candidates}
    p=OUT/'mvsplat_repair_group_hypothesis.json' if output_path is None else Path(output_path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(payload,indent=2)+'\n'); print('RESULT_JSON='+str(p),flush=True)
    if not ok: raise SystemExit(1)


def run_depthsplat(pre,device, *, cfg_override=None, output_path=None):
    sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments'))
    import audit_compile_trace as A
    import depthsplat_prevalence_unit_gcg as P
    import depthsplat_prevalence_rgb_gcg as RGB
    import depthsplat_quality as Q
    import run_depthsplat_gcg as H
    from src.contract_trace import ContractPortTracer,fit_contract_ports
    from src.reconstruction_contracts import depthsplat_contracts,plan_to_dict
    from src.repair_validation import BoundaryLawCheck,certify_repair_candidate,enumerate_group_subsets,select_minimal_closure
    from src.unit_repair import install_repair,synthesize_plan

    cfg=pre['depthsplat_group_subset'] if cfg_override is None else cfg_override; scene=cfg['scene']['scene']; chunk=cfg['scene']['chunk']; scales=[float(x) for x in pre['common']['unit_scales']]
    ex=P.load_chunk_examples(chunk); context=P.make_context(ex[scene],scene); ci=[int(x) for x in context['index'][0].tolist()]; target=RGB.make_target(ex[scene],scene,ci); target_dev=H.todev(target,device)
    model=H.make_encoder(device); contracts,literals=depthsplat_contracts(model); groups=list(cfg['repair_groups'])
    if set(c.repair_group for c in contracts)!=set(groups): raise RuntimeError('DepthSplat group set changed')
    def infer(c):
        with torch.inference_mode(): return model(H.todev(c,device),global_step=0,deterministic=True,scene_names=[scene])
    ref=infer(context)
    with torch.inference_mode(): ref_rgb=Q.render_gaussians(ref['gaussians'],target_dev,render_chunk=3)
    infer_backend=A.load_backend('depthsplat')[2]; b=cfg['boundary_thresholds']; candidates={}; accepted=[]; closure_certs={}
    subsets=enumerate_group_subsets(groups)
    for subset in subsets:
        label='none' if not subset else '+'.join(g.replace('depthsplat_','') for g in subset); selected=tuple(c for c in contracts if c.repair_group in set(subset))
        plan=synthesize_plan(selected,literals,source=f'DepthSplat group-subset hypothesis {label}')
        state={'a':1.0}; installed=install_repair(model,plan,lambda:state['a']); tracer=ContractPortTracer(model,contracts).install()
        try:
            tref,obs,order,endpoints,ratios=A.capture_suite(model,tracer,H,infer_backend,context,scene,device,scales,state=state); rows=fit_contract_ports(endpoints,order,tref,obs); reaudit=A.summarize(rows,0.05)
            state['a']=1.0; native=infer(context)
            with torch.inference_mode(): nrgb=Q.render_gaussians(native['gaussians'],target_dev,render_chunk=3)
            native_id={'depth_max_abs':max_abs(native['depths'],ref['depths']),'means_max_abs':max_abs(native['gaussians'].means,ref['gaussians'].means),'covariances_max_abs':max_abs(native['gaussians'].covariances,ref['gaussians'].covariances),'opacities_max_abs':max_abs(native['gaussians'].opacities,ref['gaussians'].opacities),'rgb_max_abs':max_abs(nrgb,ref_rgb)}
            boundary={}; refspan=A.inverse_span(context)
            for s in scales:
                sc,st=H.transform(context,s),H.transform(target,s); state['a']=A.inverse_span(sc)/refspan; pred=infer(sc)
                with torch.inference_mode(): rgb=Q.render_gaussians(pred['gaussians'],H.todev(st,device),render_chunk=3)
                boundary[str(s)]={'rgb_mae':rgb_mae(rgb,ref_rgb),'depth_rel_l2_after_undo':rel_l2(pred['depths']/s,ref['depths']),'means_rel_l2_after_undo':rel_l2(pred['gaussians'].means/s,ref['gaussians'].means),'cov_rel_l2_after_undo':rel_l2(pred['gaussians'].covariances/(s*s),ref['gaussians'].covariances)}
        finally: tracer.close(); installed.close()
        mx={k:max(v[k] for v in boundary.values()) for k in ('rgb_mae','depth_rel_l2_after_undo','means_rel_l2_after_undo','cov_rel_l2_after_undo')}
        cert=certify_repair_candidate(native_identity=native_zero(native_id),typed_closure=reaudit['failed_typed_ports']==0,boundary_checks=(
            BoundaryLawCheck('rendered_RGB_L0',mx['rgb_mae']<b['rendered_rgb_mae_lt'],mx['rgb_mae'],b['rendered_rgb_mae_lt']),
            BoundaryLawCheck('depth_L1',mx['depth_rel_l2_after_undo']<b['depth_rel_l2_after_undo_lt'],mx['depth_rel_l2_after_undo'],b['depth_rel_l2_after_undo_lt']),
            BoundaryLawCheck('Gaussian_means_L1',mx['means_rel_l2_after_undo']<b['means_rel_l2_after_undo_lt'],mx['means_rel_l2_after_undo'],b['means_rel_l2_after_undo_lt']),
            BoundaryLawCheck('Gaussian_covariance_L2',mx['cov_rel_l2_after_undo']<b['covariance_rel_l2_after_undo_lt'],mx['cov_rel_l2_after_undo'],b['covariance_rel_l2_after_undo_lt']),))
        if cert.accepted: accepted.append(list(subset))
        closure_certs[frozenset(subset)]=cert
        candidates[label]={'groups':list(subset),'plan':plan_to_dict(plan),'full_contract_reaudit':reaudit,'native_identity':native_id,'boundary':boundary,'maxima':mx,'certificate':cert.to_dict()}
        print(json.dumps({'model':'depthsplat','candidate':label,'groups':subset,'accepted':cert.accepted,'failed_typed_ports':reaudit['failed_typed_ports'],'maxima':mx,'reasons':list(cert.rejection_reasons)},sort_keys=True),flush=True)
    closure_sel=select_minimal_closure(closure_certs)
    expected=cfg['expected_unique_candidate']; expected_sorted=tuple(sorted(expected))
    ok=len(accepted)==1 and accepted[0]==expected and closure_sel.unique_minimal and closure_sel.selected_closure==expected_sorted
    payload={'metadata':{'preregistration':str(PREREG.relative_to(ROOT)),'preregistration_sha256':sha256(PREREG),'scene':scene,'chunk':chunk,'context_indices':ci,'target_indices':[int(x) for x in target['index'][0].tolist()],'scales':scales,'full_contract_reaudit':True,'candidate_count':len(subsets)},'accepted_group_subsets':accepted,'closure_selection':closure_sel.to_dict(),'expected_unique_candidate':expected,'recovered_expected_subset':ok,'candidates':candidates}
    p=OUT/'depthsplat_repair_group_hypothesis.json' if output_path is None else Path(output_path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(payload,indent=2)+'\n'); print('RESULT_JSON='+str(p),flush=True)
    if not ok: raise SystemExit(1)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['mvsplat','depthsplat'],required=True); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
    if sha256(PREREG)!=LOCKED: raise RuntimeError('grouping preregistration changed after lock')
    pre=json.loads(PREREG.read_text());
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0); torch.set_float32_matmul_precision('high')
    (run_mvsplat if args.model=='mvsplat' else run_depthsplat)(pre,device)

if __name__=='__main__': main()

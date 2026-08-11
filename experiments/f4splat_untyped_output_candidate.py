#!/usr/bin/env python3
"""Generate F4Splat output candidates from unit orbits, then certify them."""
from __future__ import annotations
import argparse, hashlib, json, sys
from dataclasses import replace
import subprocess
import tempfile
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments'))

PROTO=ROOT/'experiments'/'f4splat_untyped_output_candidate_protocol.json'
LOCKED_SHA='ec28e91f225dda4214eba0353fc121c2b0978d27d6c414048aa3de0d9b3ff453'

def restore_certificate(R, raw):
    checks=tuple(R._rv.BoundaryLawCheck(name=x['name'],passed=x['passed'],value=x['value'],threshold=x['threshold'],detail=x['detail']) for x in raw['boundary_checks'])
    return R._rv.certify_repair_candidate(native_identity=raw['native_identity'],typed_closure=raw['typed_closure'],boundary_checks=checks)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
    if hashlib.sha256(PROTO.read_bytes()).hexdigest()!=LOCKED_SHA: raise RuntimeError('F4 untyped candidate protocol changed after freeze')
    pre=json.loads(PROTO.read_text()); scales=[float(x) for x in pre['unit_scales']]
    generator=ROOT/'experiments'/'f4splat_untyped_output_generate.py'
    with tempfile.TemporaryDirectory(prefix='ur3d_f4gen_') as td:
        generated_path=Path(td)/'generated.json'
        cmd=[sys.executable,str(generator),'--chunk',pre['chunk'],'--scene',pre['scene'],'--context-indices',*[str(x) for x in pre['official_context_indices']],'--scales',*[str(x) for x in scales],'--budget-ratio',str(pre['budget_ratio']),'--device',args.device,'--out',str(generated_path)]
        subprocess.run(cmd,check=True)
        generated_artifact=json.loads(generated_path.read_text())
    generated=generated_artifact['generated_candidate_attributes']; expected=sorted(pre['expected_generated_attributes'])
    if generated!=expected: raise AssertionError(f'generated candidates {generated} != frozen {expected}')

    # Semantic evaluator is imported only after the isolated generator process has
    # exited and its candidate artifact is materialized.
    import f4splat_contract_robustness as R
    import f4splat_21scene_unit_gcg as H21
    device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0)
    examples=H21.load_examples(pre['chunk']); images_cpu,inds=H21.context_images(examples[pre['scene']],pre['scene'])
    if inds!=pre['official_context_indices']: raise AssertionError((inds,pre['official_context_indices']))
    model=R.A.F4SplatHubModel.from_pretrained(str(R.A.H.MODEL_DIR),token=None).eval().to(device); images=images_cpu.to(device)
    with torch.inference_mode():
        encoded=model.encode_context(images,frames_chunk_size=8)
        reference_scene=model.gaussians_from_encoded(encoded,budget_ratio=pre['budget_ratio'])
        target0,intr0=model.make_trajectory(reference_scene,num_frames=12,trajectory='interpolate')
        reference_render=R.A.H.render(model,reference_scene,target0,intr0,unit_scale=1.0)
    contracts,literals=R.A._rcontracts.f4splat_contracts(model); assert not literals
    base_contract=next(c for c in contracts if c.repair_group=='f4splat_gaussian_size'); base_rule=base_contract.output_paths[0]
    candidates={}; certs={}
    for attr in generated:
        contract=replace(base_contract,name=f'F4Splat generated L1 candidate:{attr}',output_paths=(replace(base_rule,path=(0,'*',attr),label=f'generated L1:{attr}'),))
        result=R.run_variant(model,encoded,reference_scene,reference_render,(contract,),scales,pre['budget_ratio'])
        candidates[attr]=result; certs[attr]=restore_certificate(R,result['certificate'])
    selection=R._rv.select_unique_hypothesis(certs); wanted=pre['expected_unique_selected_attribute']; recovered=selection.unique and selection.selected_label==wanted
    if not recovered: raise AssertionError(f'failed generated-candidate selection: {selection}')
    payload={'metadata':{'protocol':str(PROTO.relative_to(ROOT)),'protocol_sha256':LOCKED_SHA,'model':'F4Splat released re10k-2view','chunk':pre['chunk'],'scene':pre['scene'],'context_indices':inds,'scales':scales,'candidate_generation_isolated_subprocess':True,'candidate_generation_imports_unitrepair_contracts':generated_artifact['metadata']['imports_unitrepair_contracts'],'candidate_generation_reads_expected_candidate_set':generated_artifact['metadata']['reads_expected_candidate_set'],'candidate_generation_reads_known_output_path':False,'evaluation_complete_interface':pre['declared_complete_interface_for_evaluation'],'claim_boundary':pre['claim_boundary']},'leaf_orbits':generated_artifact['leaf_orbits'],'generated_candidate_attributes':generated,'selection':selection.to_dict(),'expected_selected_attribute':wanted,'recovered_correct_port':recovered,'candidates':candidates}
    out=ROOT/'results'/'f4splat_untyped_output_candidate.json'; out.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'result':str(out),'generated':generated,'selection':selection.to_dict()},indent=2),flush=True)

if __name__=='__main__': main()

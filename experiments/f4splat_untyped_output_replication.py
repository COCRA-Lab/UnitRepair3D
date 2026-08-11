#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, sys
from dataclasses import replace
import subprocess
import tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments'))
PROTO=ROOT/'experiments'/'f4splat_untyped_output_replication_protocol.json'; LOCKED_SHA='4273d243610b818317c1154742f831b07ce70cab037d7f6e2ec905a54e145249'

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,required=True,choices=range(4)); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
 if hashlib.sha256(PROTO.read_bytes()).hexdigest()!=LOCKED_SHA: raise RuntimeError('F4 output replication protocol changed after freeze')
 pre=json.loads(PROTO.read_text()); sr=pre['scenes'][args.scene_index]; scales=[float(x) for x in pre['unit_scales']]
 generator=ROOT/'experiments'/'f4splat_untyped_output_generate.py'
 with tempfile.TemporaryDirectory(prefix='ur3d_f4repgen_') as td:
  generated_path=Path(td)/'generated.json'
  cmd=[sys.executable,str(generator),'--chunk',sr['chunk'],'--scene',sr['scene'],'--context-indices',*[str(x) for x in sr['official_context_indices']],'--scales',*[str(x) for x in scales],'--budget-ratio',str(pre['budget_ratio']),'--device',args.device,'--out',str(generated_path)]
  subprocess.run(cmd,check=True)
  generated_artifact=json.loads(generated_path.read_text())
 generated=generated_artifact['generated_candidate_attributes']; expected=sorted(pre['expected_generated_attributes']); generated_ok=generated==expected
 if not generated_ok: raise AssertionError((generated,expected))

 import f4splat_contract_robustness as R
 import f4splat_21scene_unit_gcg as H21
 import f4splat_untyped_output_candidate as U
 device=torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0)
 examples=H21.load_examples(sr['chunk']); images_cpu,inds=H21.context_images(examples[sr['scene']],sr['scene']); assert inds==sr['official_context_indices']
 model=R.A.F4SplatHubModel.from_pretrained(str(R.A.H.MODEL_DIR),token=None).eval().to(device); images=images_cpu.to(device)
 with torch.inference_mode():
  encoded=model.encode_context(images,frames_chunk_size=8); ref=model.gaussians_from_encoded(encoded,budget_ratio=pre['budget_ratio']); target0,intr0=model.make_trajectory(ref,num_frames=12,trajectory='interpolate'); ref_render=R.A.H.render(model,ref,target0,intr0,unit_scale=1.0)
 contracts,literals=R.A._rcontracts.f4splat_contracts(model); assert not literals
 bc=next(c for c in contracts if c.repair_group=='f4splat_gaussian_size'); br=bc.output_paths[0]; candidates={}; certs={}
 for attr in generated:
  c=replace(bc,name=f'F4 generated L1:{attr}',output_paths=(replace(br,path=(0,'*',attr),label=f'generated L1:{attr}'),)); result=R.run_variant(model,encoded,ref,ref_render,(c,),scales,pre['budget_ratio']); candidates[attr]=result; certs[attr]=U.restore_certificate(R,result['certificate'])
 selection=R._rv.select_unique_hypothesis(certs); recovered=selection.unique and selection.selected_label==pre['expected_unique_selected_attribute']
 payload={'metadata':{'protocol':str(PROTO.relative_to(ROOT)),'protocol_sha256':LOCKED_SHA,'scene_index':args.scene_index,**sr,'candidate_generation_isolated_subprocess':True,'candidate_generation_imports_unitrepair_contracts':generated_artifact['metadata']['imports_unitrepair_contracts'],'candidate_generation_reads_expected_candidate_set':generated_artifact['metadata']['reads_expected_candidate_set'],'candidate_generation_reads_known_output_path':False,'claim_boundary':pre['claim_boundary']},'leaf_orbits':generated_artifact['leaf_orbits'],'generated_candidate_attributes':generated,'generated_set_exact':generated_ok,'selection':selection.to_dict(),'recovered_correct_port':recovered,'candidate_acceptance':{k:v['certificate']['accepted'] for k,v in candidates.items()},'candidate_rgb_mae':{k:v['boundary']['rgb_mae'] for k,v in candidates.items()},'all_pass':generated_ok and recovered}
 out=ROOT/'results'/f'f4splat_untyped_output_replication_{args.scene_index}.json'; out.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps({'result':str(out),'scene_index':args.scene_index,'generated':generated,'selection':selection.to_dict(),'all_pass':payload['all_pass']},indent=2))
 if not payload['all_pass']: raise SystemExit(1)

if __name__=='__main__': main()

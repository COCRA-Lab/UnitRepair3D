#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'experiments'/'repair_group_multiscene_replication_prereg.json'
LOCKED='a2607b6566882d492cd962c13bea2cff54844fd88c90a65a8d15b6927ee9ae40'
R=ROOT/'results'/'repair_group_multiscene'; OUT=ROOT/'results'/'repair_group_multiscene_summary.json'
FULL=['depthsplat_inverse_depth_refiner','depthsplat_gaussian_regressor','depthsplat_gaussian_size']

def main():
    if hashlib.sha256(P.read_bytes()).hexdigest()!=LOCKED: raise RuntimeError('replication prereg changed')
    pre=json.loads(P.read_text()); models={}; total=correct=wrong_accept=0; all_native=True
    for model in ('depthsplat','mvsplat'):
        rows=[]
        for i,spec in enumerate(pre[model]['scenes']):
            path=R/f'{model}_scene{i}.json'
            if not path.exists(): raise RuntimeError(f'missing {path}')
            x=json.loads(path.read_text()); meta=x['metadata']
            if meta.get('replication_preregistration_sha256')!=LOCKED or meta['scene']!=spec['scene'] or meta['chunk']!=spec['chunk']: raise RuntimeError(f'identity mismatch {path}')
            total+=1
            if model=='depthsplat':
                ok=bool(x['recovered_expected_subset']) and x['accepted_group_subsets']==[FULL]
                for c in x['candidates'].values():
                    if c['groups']!=FULL and c['certificate']['accepted']: wrong_accept+=1
                    all_native &= all(float(v)==0.0 for v in c['native_identity'].values())
                selected=FULL if ok else x['accepted_group_subsets']
            else:
                ok=bool(x['recovered_expected_closure']) and x['selection']['accepted_labels']==['both'] and x['selection']['selected_label']=='both'
                for label,c in x['candidates'].items():
                    if label!='both' and c['certificate']['accepted']: wrong_accept+=1
                    all_native &= all(float(v)==0.0 for v in c['native_identity'].values())
                selected=x['selection']
            correct+=ok
            rows.append({'scene':spec['scene'],'chunk':spec['chunk'],'correct':ok,'selected':selected})
        models[model]={'scene_searches':len(rows),'correct_closure_recoveries':sum(r['correct'] for r in rows),'rows':rows}
    result={'metadata':{'preregistration':str(P.relative_to(ROOT)),'preregistration_sha256':LOCKED,'distinct_physical_scenes':8},'models':models,'aggregate':{'scene_searches':total,'correct_closure_recoveries':correct,'improper_candidates_accepted':wrong_accept,'all_candidates_native_exact':all_native}}
    result['all_pass']=total==8 and correct==8 and wrong_accept==0 and all_native and all(models[m]['correct_closure_recoveries']==4 for m in models)
    OUT.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
    if not result['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()

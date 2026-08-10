#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'experiments'/'port_location_multiscene_replication_prereg.json'
R=ROOT/'results'/'port_location_multiscene'
OUT=ROOT/'results'/'port_location_multiscene_summary.json'
LOCKED='038a26337b489fec3b3cbc68dc0f8c6772e90bd2a94a636b57c9187edc067202'


def native_exact(model,row):
    key='native_identity_max_abs' if model=='f4splat' else 'native_identity'
    return all(float(v)==0.0 for v in row[key].values())


def main():
    import hashlib
    if hashlib.sha256(P.read_bytes()).hexdigest()!=LOCKED: raise RuntimeError('prereg changed')
    pre=json.loads(P.read_text())
    models={}; total=correct=0; all_native=True; wrong_accepted=0
    for model,cfg in pre['models'].items():
        rows=[]; correct_rgb=[]
        for i,scene in enumerate(cfg['scenes']):
            path=R/f'{model}_scene{i}.json'
            if not path.exists(): raise RuntimeError(f'missing {path}')
            x=json.loads(path.read_text())
            if x['metadata']['scene']!=scene['scene'] or x['metadata']['chunk']!=scene['chunk']: raise RuntimeError(f'scene mismatch {path}')
            if x['metadata']['preregistration_sha256']!=LOCKED: raise RuntimeError(f'protocol mismatch {path}')
            total+=1; ok=bool(x['recovered_expected_port']); correct+=ok
            cand=x['candidates']; native=all(native_exact(model,v) for v in cand.values()); all_native &= native
            for label,v in cand.items():
                if label!=cfg['expected_unique_candidate'] and v['certificate']['accepted']: wrong_accepted+=1
            sel=cand[cfg['expected_unique_candidate']]
            if model=='f4splat':
                correct_rgb += [float(v) for v in sel['boundary']['rgb_mae'].values()]
            else:
                correct_rgb += [float(v['rgb_mae']) for v in sel['boundary'].values()]
            rows.append({'scene':scene['scene'],'chunk':scene['chunk'],'selection':x['selection'],'recovered_expected_port':ok,'all_candidates_native_exact':native})
        models[model]={
            'scene_searches':len(rows), 'correct_unique_selections':sum(r['recovered_expected_port'] for r in rows),
            'all_candidates_native_exact':all(r['all_candidates_native_exact'] for r in rows),
            'correct_candidate_rgb_mae':{'min':min(correct_rgb),'median':statistics.median(correct_rgb),'max':max(correct_rgb)},
            'rows':rows,
        }
    result={
        'metadata':{'preregistration':str(P.relative_to(ROOT)),'preregistration_sha256':LOCKED,'distinct_physical_scenes':12,'unit_scales':pre['unit_scales'],'counting_note':pre['acceptance']['counting_note']},
        'models':models,
        'aggregate':{'scene_searches':total,'correct_unique_selections':correct,'wrong_candidates_accepted':wrong_accepted,'all_candidates_native_exact':all_native},
    }
    result['all_pass']= total==12 and correct==12 and wrong_accepted==0 and all_native and all(v['correct_unique_selections']==4 for v in models.values())
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['all_pass']: raise SystemExit(1)

if __name__=='__main__': main()

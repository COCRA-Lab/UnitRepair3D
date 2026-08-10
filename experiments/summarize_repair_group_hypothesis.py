#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'experiments'/'repair_group_hypothesis_prereg.json'
LOCKED='6bdbbac48fac528813862bcad1a82828ed39429af7246010b35572a9bb286d89'
OUT=ROOT/'results'/'repair_group_hypothesis_summary.json'

def main():
    if hashlib.sha256(P.read_bytes()).hexdigest()!=LOCKED: raise RuntimeError('prereg changed')
    mv=json.load(open(ROOT/'results'/'mvsplat_repair_group_hypothesis.json'))
    ds=json.load(open(ROOT/'results'/'depthsplat_repair_group_hypothesis.json'))
    mv_native=all(all(float(v)==0.0 for v in c['native_identity'].values()) for c in mv['candidates'].values())
    ds_native=all(all(float(v)==0.0 for v in c['native_identity'].values()) for c in ds['candidates'].values())
    full_label='inverse_depth_refiner+gaussian_regressor+gaussian_size'
    checks={
      'protocol_hashes_match': mv['metadata']['preregistration_sha256']==LOCKED and ds['metadata']['preregistration_sha256']==LOCKED,
      'mvsplat_unique_both': mv['recovered_expected_closure'] and mv['selection']['accepted_labels']==['both'] and mv['selection']['selected_label']=='both' and mv['closure_selection']['unique_minimal'] and set(mv['closure_selection']['selected_closure'])=={'MVSplat full-resolution disparity-refiner input','MVSplat disparity-refiner output head'},
      'mvsplat_partial_closures_rejected': all(not mv['candidates'][k]['certificate']['accepted'] for k in ('none','input_only','output_only')),
      'mvsplat_full_reaudit_closes_only_both': mv['candidates']['both']['full_contract_reaudit']['failed_typed_ports']==0 and all(mv['candidates'][k]['full_contract_reaudit']['failed_typed_ports']>0 for k in ('none','input_only','output_only')),
      'depthsplat_unique_full_subset': ds['recovered_expected_subset'] and ds['accepted_group_subsets']==[ds['expected_unique_candidate']] and ds['closure_selection']['unique_minimal'] and set(ds['closure_selection']['selected_closure'])==set(ds['expected_unique_candidate']),
      'depthsplat_all_proper_subsets_rejected': all(not c['certificate']['accepted'] for k,c in ds['candidates'].items() if k!=full_label),
      'depthsplat_full_reaudit_closes_only_full': ds['candidates'][full_label]['full_contract_reaudit']['failed_typed_ports']==0 and all(c['full_contract_reaudit']['failed_typed_ports']>0 for k,c in ds['candidates'].items() if k!=full_label),
      'all_candidates_native_exact': mv_native and ds_native,
    }
    result={'metadata':{'preregistration':str(P.relative_to(ROOT)),'preregistration_sha256':LOCKED,'scientific_scope':'closure-set selection among already typed and located interfaces; literals remain fixed correct'},'mvsplat':{'selection':mv['selection'],'closure_selection':mv['closure_selection'],'candidate_maxima':{k:v['maxima'] for k,v in mv['candidates'].items()}},'depthsplat':{'accepted_group_subsets':ds['accepted_group_subsets'],'closure_selection':ds['closure_selection'],'candidate_maxima':{k:v['maxima'] for k,v in ds['candidates'].items()}},'checks':checks,'all_pass':all(checks.values())}
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()

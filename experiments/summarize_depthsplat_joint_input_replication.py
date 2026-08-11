#!/usr/bin/env python3
"""Summarize prospective DepthSplat joint input-channel + L^k replication."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PRE=ROOT/'experiments/depthsplat_joint_input_replication_prereg.json'
PRO=ROOT/'experiments/depthsplat_joint_input_replication_protocol.json'
RUN=ROOT/'experiments/depthsplat_joint_input_replication.py'
GEN=ROOT/'experiments/depthsplat_untyped_regressor_generate.py'
LOCK_PRE='00b79009a4de39aded72779bca2fc7198dd23614902e1097b4a1152a2d63fb50'
LOCK_PRO='1122329353379cdae6e2008b379bbcc6c41385e13404d24ac821711609b30356'
LOCK_RUN='208623ee467274b5b33bbc751037d967fc8a339f1ae9dbbed389ff2d67a5abbe'
LOCK_GEN='eb2e2ae26ab6b7b8ac86a970476cdbbe0579fd8dc32e0d819bda39144365528e'
OUT=ROOT/'results/depthsplat_joint_input_replication_summary.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 for p,h,n in [(PRE,LOCK_PRE,'prereg'),(PRO,LOCK_PRO,'protocol'),(RUN,LOCK_RUN,'runner'),(GEN,LOCK_GEN,'generator')]:
  if sha(p)!=h: raise RuntimeError(f'{n} changed after freeze')
 pre=json.load(open(PRE)); pro=json.load(open(PRO)); expected=pre['expected_replication_selection']; rows=[]
 for i,spec in enumerate(pro['scenes']):
  p=ROOT/'results/depthsplat_joint_input_replication'/f'scene{i}.json'
  if not p.exists(): raise FileNotFoundError(p)
  x=json.load(open(p)); md=x['metadata']; sel=x['selection']; chans=x['generated_candidate_channels']; candidate_count=len(chans)*len(pro['candidate_exponents'])
  all_native=all(all(float(v)==0.0 for v in c['native_identity'].values()) for c in x['candidates'].values())
  no_leak=(md['candidate_generator_isolated'] and not md['candidate_generator_metadata']['imports_unitrepair_contracts'] and not md['candidate_generator_metadata']['reads_semantic_spec'] and not md['candidate_generator_metadata']['reads_expected_channel'] and not md['candidate_generator_metadata']['reads_expected_exponent'] and md['expected_target_visible_to_runner'] is False and md['target_live_contract_rule_read_for_search'] is False)
  full_grid=x['candidate_count']==candidate_count and set(x['candidates'])=={f'ch{c}|L^{int(k)}' for c in chans for k in pro['candidate_exponents']}
  target=x['candidates'].get(expected); target_ok=bool(target and target['certificate']['accepted'] and target['typed_reaudit']['failed_typed_ports']==0 and all(z['rgb_mae']<float(pro['boundary_thresholds']['rendered_rgb_mae_lt']) for z in target['boundary'].values()))
  unique=sel['unique'] and sel['selected_label']==expected and sel['accepted_labels']==[expected]
  center=int(x['generator_anomaly']['center_channel']); orbit=next(r for r in x['generator_channel_orbits'] if int(r['channel'])==center); semantic_k=int(expected.split('L^')[1])
  rows.append({'scene_index':i,'scene':spec['scene'],'chunk':spec['chunk'],'generated_candidate_channels':chans,'candidate_count':x['candidate_count'],'selection':sel,'anomaly_center_channel':center,'anomaly_raw_best_fit_exponent':int(orbit['best_fit_exponent']),'anomaly_l0_gap':float(orbit['l0_gap']),'anomaly_gap_ratio':float(x['generator_anomaly']['gap_ratio']),'raw_empirical_exponent_differs_from_selected_semantic_exponent':int(orbit['best_fit_exponent'])!=semantic_k,'all_candidates_native_exact':all_native,'no_semantic_answer_leakage':no_leak,'full_generated_channel_by_exponent_grid':full_grid,'selected_certificate_passes':target_ok,'replication_success':unique and target_ok and all_native and no_leak and full_grid})
 checks={'all_four_results_present':len(rows)==4,'four_of_four_unique_expected_selection':sum(r['replication_success'] for r in rows)==4,'all_answer_free':all(r['no_semantic_answer_leakage'] for r in rows),'all_full_grids':all(r['full_generated_channel_by_exponent_grid'] for r in rows),'all_candidates_native_exact':all(r['all_candidates_native_exact'] for r in rows),'all_selected_certificates_pass':all(r['selected_certificate_passes'] for r in rows),'distinct_chunks':len({r['chunk'] for r in rows})==4}
 payload={'metadata':{'preregistration':str(PRE.relative_to(ROOT)),'preregistration_sha256':LOCK_PRE,'execution_protocol':str(PRO.relative_to(ROOT)),'execution_protocol_sha256':LOCK_PRO,'runner':str(RUN.relative_to(ROOT)),'runner_sha256':LOCK_RUN,'candidate_generator':str(GEN.relative_to(ROOT)),'candidate_generator_sha256':LOCK_GEN,'expected_selection':expected,'expected_selection_absent_from_execution_protocol_and_runner':pre['expected_selection_is_absent_from_execution_protocol_and_runner'],'claim_boundary':pre['claim_boundary']},'aggregate':{'scene_searches':len(rows),'successful_replications':sum(r['replication_success'] for r in rows),'candidate_searches':sum(r['candidate_count'] for r in rows),'distinct_chunks':len({r['chunk'] for r in rows}),'raw_empirical_exponent_differs_from_selected_semantic_exponent':sum(r['raw_empirical_exponent_differs_from_selected_semantic_exponent'] for r in rows)},'rows':rows,'checks':checks,'all_pass':all(checks.values())}
 OUT.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps(payload,indent=2)); raise SystemExit(0 if payload['all_pass'] else 1)
if __name__=='__main__': main()

#!/usr/bin/env python3
"""Summarize the UnitRepair3D unit-ABI / untyped-discovery extension."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
PROTO=ROOT/'experiments'/'untyped_interface_scan_replication_protocol.json'
ABI_PROTO=ROOT/'experiments'/'internal_unit_abi_fault_protocol.json'
BIN_PROTO=ROOT/'experiments'/'internal_unit_abi_binary_control_protocol.json'

def load(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def max_metric(row):
 return max(float(row[k]) for k in ('rgb_mae','depth_rel_l2_after_undo','means_rel_l2_after_undo','cov_rel_l2_after_undo'))

pre=load(PROTO)
scanner={}
all_scan_pass=True
for model in ('depthsplat','mvsplat'):
 rows=[]
 for i, scene in enumerate(pre['scenes']):
  p=R/f'untyped_interface_scan_{model}_blind{i}.json'; d=load(p); top=d['ranked_candidates'][0]; nz=top['reliable_nonzero_channels']
  if model=='depthsplat':
   neighborhood=top['module_path'].startswith('depth_predictor.upsampler')
   channel_ok=len(nz)==1 and nz[0]['channel']==352 and nz[0]['best_fit_exponent']==-1
  else:
   neighborhood=top['module_path'].startswith('depth_predictor.refine_unet')
   channel_ok=len(nz)==1 and nz[0]['channel']==35 and nz[0]['best_fit_exponent']==-1
  no_semantics=(d['metadata']['uses_contract_specs'] is False and d['metadata']['uses_known_semantic_port_locations'] is False)
  passed=bool(top['mixed_dimension_score']>0 and neighborhood and channel_ok and no_semantics)
  all_scan_pass &= passed
  rows.append({'scene':d['metadata']['scene'],'chunk':scene['chunk'],'rank1_module':top['module_path'],'rank1_score':top['mixed_dimension_score'],'nonzero_channels':nz,'uses_contract_specs':d['metadata']['uses_contract_specs'],'uses_known_semantic_port_locations':d['metadata']['uses_known_semantic_port_locations'],'pass':passed,'evidence':str(p.relative_to(ROOT))})
 scanner[model]={'scene_searches':len(rows),'rank1_successes':sum(x['pass'] for x in rows),'rows':rows}

abi={}
for model in ('depthsplat','mvsplat'):
 d=load(R/f'internal_unit_abi_fault_{model}.json'); b=load(R/f'internal_unit_abi_binary_control_{model}.json')
 local=d['local_link_metrics']; glob=d['best_global_metrics']; binary=b['local_link_metrics']
 abi[model]={
  'best_global_scale':d['best_global_scale_on_frozen_grid'],
  'best_global_metrics':glob,
  'best_global_max_metric':max_metric(glob),
  'centimeter_local_metrics':local,
  'centimeter_local_max_metric':max_metric(local),
  'centimeter_strict_1e5_gate':d['local_link_all_le_1e-5'],
  'minimax_improvement_best_global_over_local':max_metric(glob)/max(max_metric(local),1e-30),
  'binary_exact_local_metrics':binary,
  'binary_exact':all(float(v)==0.0 for v in binary.values()),
 }

replication={}
rep_all=True
for model in ('depthsplat','mvsplat'):
 rows=[]
 for i in range(4):
  p=R/f'internal_unit_abi_multiscene_{model}_{i}.json'; d=load(p)
  rep_all &= bool(d['all_pass'])
  rows.append({
   'scene':d['metadata']['scene'],'chunk':d['metadata']['chunk'],
   'centimeter_fault_max_error':d['centimeter_fault_max_error'],
   'centimeter_local_max_error':d['centimeter_local_max_error'],
   'centimeter_minimax_improvement':d['centimeter_minimax_improvement'],
   'binary_exact':d['checks']['binary_exact'],'all_pass':d['all_pass'],
   'evidence':str(p.relative_to(ROOT)),
  })
 replication[model]={
  'scene_searches':4,
  'passes':sum(x['all_pass'] for x in rows),
  'fault_max_range':[min(x['centimeter_fault_max_error'] for x in rows),max(x['centimeter_fault_max_error'] for x in rows)],
  'local_max_range':[min(x['centimeter_local_max_error'] for x in rows),max(x['centimeter_local_max_error'] for x in rows)],
  'improvement_range':[min(x['centimeter_minimax_improvement'] for x in rows),max(x['centimeter_minimax_improvement'] for x in rows)],
  'binary_exact_scenes':sum(x['binary_exact'] for x in rows),
  'rows':rows,
 }

f4_single=load(R/'f4splat_untyped_output_candidate.json')
f4_rep_rows=[]
for i in range(4):
 d=load(R/f'f4splat_untyped_output_replication_{i}.json')
 f4_rep_rows.append({
  'scene':d['metadata']['scene'],'chunk':d['metadata']['chunk'],
  'generated_candidate_attributes':d['generated_candidate_attributes'],
  'selection':d['selection'],'all_pass':d['all_pass'],
  'candidate_generation_isolated_subprocess':d['metadata']['candidate_generation_isolated_subprocess'],
  'candidate_generation_imports_unitrepair_contracts':d['metadata']['candidate_generation_imports_unitrepair_contracts'],
  'candidate_generation_reads_expected_candidate_set':d['metadata']['candidate_generation_reads_expected_candidate_set'],
  'candidate_generation_reads_known_output_path':d['metadata']['candidate_generation_reads_known_output_path'],
  'evidence':f'results/f4splat_untyped_output_replication_{i}.json',
 })
f4_output={
 'development_heldout':{
  'generated_candidate_attributes':f4_single['generated_candidate_attributes'],
  'selection':f4_single['selection'],'recovered_correct_port':f4_single['recovered_correct_port'],
  'candidate_generation_isolated_subprocess':f4_single['metadata']['candidate_generation_isolated_subprocess'],
  'candidate_generation_imports_unitrepair_contracts':f4_single['metadata']['candidate_generation_imports_unitrepair_contracts'],
  'candidate_generation_reads_expected_candidate_set':f4_single['metadata']['candidate_generation_reads_expected_candidate_set'],
  'candidate_generation_reads_known_output_path':f4_single['metadata']['candidate_generation_reads_known_output_path'],
 },
 'replication':{
  'scene_searches':4,'passes':sum(x['all_pass'] for x in f4_rep_rows),
  'all_candidate_sets_identical':len({tuple(x['generated_candidate_attributes']) for x in f4_rep_rows})==1,
  'all_unique_scales':all(x['selection']=={'accepted_labels':['scales'],'unique':True,'selected_label':'scales'} for x in f4_rep_rows),
  'all_generation_isolated':all(x['candidate_generation_isolated_subprocess'] and not x['candidate_generation_imports_unitrepair_contracts'] and not x['candidate_generation_reads_expected_candidate_set'] and not x['candidate_generation_reads_known_output_path'] for x in f4_rep_rows),
  'rows':f4_rep_rows,
 },
 'scope':'automatic output-attribute candidate generation inside an already-declared complete F4Splat postprocess interface; semantic L1 assignment and complete method-boundary discovery are not automatic',
}

checks={
 'untyped_blind_scan_8_of_8': all_scan_pass and sum(scanner[m]['rank1_successes'] for m in scanner)==8,
 'depthsplat_cm_local_link_exact': abi['depthsplat']['centimeter_local_max_metric']==0.0 and abi['depthsplat']['centimeter_strict_1e5_gate'] is True,
 'mvsplat_cm_strict_gate_preserved_negative': abi['mvsplat']['centimeter_strict_1e5_gate'] is False,
 'mvsplat_cm_local_link_materially_beats_global_grid': abi['mvsplat']['centimeter_local_max_metric']<0.01 and abi['mvsplat']['best_global_max_metric']>0.5,
 'binary_exact_control_both_exact': all(abi[m]['binary_exact'] for m in abi),
 'internal_abi_multiscene_replication_8_of_8': rep_all and sum(replication[m]['passes'] for m in replication)==8 and all(replication[m]['binary_exact_scenes']==4 for m in replication),
 'f4_untyped_output_replication_4_of_4': f4_output['replication']['passes']==4 and f4_output['replication']['all_candidate_sets_identical'] and f4_output['replication']['all_unique_scales'] and f4_output['replication']['all_generation_isolated'],
 'automatic_candidate_generation_12_of_12': all_scan_pass and sum(scanner[m]['rank1_successes'] for m in scanner)==8 and f4_output['replication']['passes']==4,
}
payload={
 'metadata':{
  'scanner_protocol':str(PROTO.relative_to(ROOT)),'scanner_protocol_sha256':sha(PROTO),
  'internal_abi_protocol':str(ABI_PROTO.relative_to(ROOT)),'internal_abi_protocol_sha256':sha(ABI_PROTO),
  'binary_control_protocol':str(BIN_PROTO.relative_to(ROOT)),'binary_control_protocol_sha256':sha(BIN_PROTO),
  'claim_boundary':'Untyped scanning is automatic candidate generation, not automatic semantic typing. The cm/m MVSplat 1e-5 gate is negative and remains negative; the power-of-two control is explicitly post-hoc numerical diagnosis.'
 },
 'untyped_interface_scan':scanner,
 'internal_unit_abi':abi,
 'internal_unit_abi_multiscene_replication':replication,
 'f4_untyped_output_candidate_generation':f4_output,
 'checks':checks,
 'all_checks_pass':all(checks.values()),
}
out=R/'unit_abi_extension_summary.json'; out.write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps({'result':str(out),'checks':checks,'scanner_successes':sum(scanner[m]['rank1_successes'] for m in scanner),'scanner_total':8,'abi':{m:{'global_max':abi[m]['best_global_max_metric'],'cm_local_max':abi[m]['centimeter_local_max_metric'],'cm_gate':abi[m]['centimeter_strict_1e5_gate'],'binary_exact':abi[m]['binary_exact']} for m in abi}},indent=2))
if not payload['all_checks_pass']: raise SystemExit(1)

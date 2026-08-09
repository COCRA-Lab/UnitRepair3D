from __future__ import annotations
import csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def rows(path):
    out=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith('{'):
            try: out.append(json.loads(line))
            except json.JSONDecodeError: pass
    return out

def result_map(path):
    return {float(r['scale']):r for r in rows(path) if r.get('kind')=='scale' or (r.get('event')=='result' and r.get('kind')=='scale')}

pairs=[
 ('DepthSplat','scene0',2,'results/depthsplat_gcg_scene0_2v_mild.jsonl','results/depthsplat_dimensional_wrapper.jsonl'),
 ('DepthSplat','scene1',2,'results/depthsplat_gcg_scene1_2v_mild.jsonl','results/dimensional_depthsplat_scene1_2v.jsonl'),
 ('DepthSplat','scene0',4,'results/depthsplat_gcg_scene0_4v_mild.jsonl','results/dimensional_depthsplat_scene0_4v.jsonl'),
 ('DepthSplat','scene0',6,'results/depthsplat_gcg_scene0_6v_mild.jsonl','results/dimensional_depthsplat_scene0_6v.jsonl'),
 ('MVSplat','scene0',2,'results/mvsplat_gcg_scene0_2v_mild.jsonl','results/mvsplat_dimensional_wrapper.jsonl'),
 ('MVSplat','scene1',2,'results/mvsplat_gcg_scene1_2v_mild.jsonl','results/dimensional_mvsplat_scene1_2v.jsonl'),
 ('MVSplat','scene0',4,'results/raw_mvsplat_scene0_4v_mild.jsonl','results/dimensional_mvsplat_scene0_4v.jsonl'),
 ('MVSplat','scene0',6,'results/raw_mvsplat_scene0_6v_mild.jsonl','results/dimensional_mvsplat_scene0_6v.jsonl'),
]
records=[]
for model,scene,v,rawp,fixp in pairs:
    raw=result_map(rawp); fix=result_map(fixp)
    for s in (0.8,1.25):
        if s not in raw or s not in fix: continue
        rr,ff=raw[s],fix[s]
        rd=rr['depth_rel_l2_after_undo']; fd=ff['depth_rel_l2_after_undo']; rc=rr['cov_rel_l2_after_undo']; fc=ff['cov_rel_l2_after_undo']
        records.append({'model':model,'scene':scene,'views':v,'scale':s,'raw_depth_rel_l2':rd,'fixed_depth_rel_l2':fd,'depth_improvement_x':rd/fd,'raw_cov_rel_l2':rc,'fixed_cov_rel_l2':fc,'cov_improvement_x':rc/fc})
out=ROOT/'results/units_summary.csv'
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)
print(out)
for r in records: print(json.dumps(r,sort_keys=True))
# geometric means are more meaningful for multiplicative improvement factors
import math
for model in ('DepthSplat','MVSplat'):
    rs=[r for r in records if r['model']==model]
    gd=math.exp(sum(math.log(r['depth_improvement_x']) for r in rs)/len(rs)); gc=math.exp(sum(math.log(r['cov_improvement_x']) for r in rs)/len(rs))
    print(json.dumps({'model':model,'n_conditions':len(rs),'geomean_depth_improvement_x':gd,'geomean_cov_improvement_x':gc}))

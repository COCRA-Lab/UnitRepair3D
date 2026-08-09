from __future__ import annotations
import csv, json, math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def jrows(path):
    out=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith('{'):
            try: out.append(json.loads(line))
            except json.JSONDecodeError: pass
    return out

def geomean(xs, eps=1e-12):
    return math.exp(sum(math.log(max(float(x),eps)) for x in xs)/len(xs))

def ds_raw(path):
    rs=[r for r in jrows(path) if r.get('event')=='result' and r.get('kind')=='scale' and r['scale'] in (0.8,1.25)]
    return geomean([r['means_rel_l2_after_undo'] for r in rs]), geomean([r['cov_rel_l2_after_undo'] for r in rs])
def ds_fix(path):
    rs=[r for r in jrows(path) if r.get('kind')=='scale' and r['scale'] in (0.8,1.25)]
    ident=next(r for r in jrows(path) if r.get('kind')=='identity_preservation')
    return geomean([r['means_rel_l2_after_undo'] for r in rs]), geomean([r['cov_rel_l2_after_undo'] for r in rs]), ident['means_rel_l2'], ident['cov_rel_l2']
def ds_canon(path):
    rows=jrows(path); setup=next(r for r in rows if r.get('event')=='setup'); rs=[r for r in rows if r.get('event')=='result' and r.get('kind')=='scale' and r['scale'] in (0.8,1.25)]
    return geomean([r['means_rel_l2_after_undo'] for r in rs]), geomean([r['cov_rel_l2_after_undo'] for r in rs]), setup['intervention_drift']['means_rel_l2'], setup['intervention_drift']['cov_rel_l2']
def mv_raw(path):
    rs=[r for r in jrows(path) if r.get('event')=='result' and r.get('kind')=='scale' and r['scale'] in (0.8,1.25)]
    return geomean([r['means_rel_l2_after_undo'] for r in rs]), geomean([r['cov_rel_l2_after_undo'] for r in rs])
def mv_fix(path):
    rows=jrows(path); rs=[r for r in rows if r.get('kind')=='scale' and r['scale'] in (0.8,1.25)]; ident=next(r for r in rows if r.get('kind')=='identity_preservation')
    return geomean([r['means_rel_l2_after_undo'] for r in rs]), geomean([r['cov_rel_l2_after_undo'] for r in rs]), ident['means_rel_l2'], ident['cov_rel_l2']
def tg(path):
    rows=jrows(path); setup=next(r for r in rows if r.get('event')=='setup'); rs=[r for r in rows if r.get('event')=='scale' and r['scale'] in (0.8,1.25)]
    raw_m=geomean([r['constant_after_external_undo']['means_rel_l2'] for r in rs]); raw_s=geomean([r['constant_after_external_undo']['scales_rel_l2'] for r in rs])
    can_m=geomean([r['distance_internal_gcg']['means_rel_l2'] for r in rs]); can_s=geomean([r['distance_internal_gcg']['scales_rel_l2'] for r in rs])
    drift=setup['distance_intervention']
    return raw_m,raw_s,can_m,can_s,drift['means_rel_l2'],drift['scales_rel_l2']

records=[]
def add(model,scene,method,g_mean,g_shape,i_mean,i_shape,shape_name):
    records.append(dict(model=model,scene=scene,method=method,orbit_gcg_mean=g_mean,orbit_gcg_shape=g_shape,intervention_mean=i_mean,intervention_shape=i_shape,shape_metric=shape_name))

for scene,rawp,fixp,canp in [
 ('scene0','results/depthsplat_gcg_scene0_2v_mild.jsonl','results/depthsplat_dimensional_wrapper.jsonl','results/deterministic_canon_scene0_2v.jsonl'),
 ('scene1','results/depthsplat_gcg_scene1_2v_mild.jsonl','results/dimensional_depthsplat_scene1_2v.jsonl','results/deterministic_canon_scene1_2v.jsonl')]:
    rm,rc=ds_raw(rawp); fm,fc,im,ic=ds_fix(fixp); cm,cc,cim,cic=ds_canon(canp)
    add('DepthSplat',scene,'released',rm,rc,0.0,0.0,'covariance')
    add('DepthSplat',scene,'camera-canonicalize',cm,cc,cim,cic,'covariance')
    add('DepthSplat',scene,'anchored-units-retrofit',fm,fc,im,ic,'covariance')
for scene,rawp,fixp in [
 ('scene0','results/mvsplat_gcg_scene0_2v_mild.jsonl','results/mvsplat_dimensional_wrapper.jsonl'),
 ('scene1','results/mvsplat_gcg_scene1_2v_mild.jsonl','results/dimensional_mvsplat_scene1_2v.jsonl')]:
    rm,rc=mv_raw(rawp); fm,fc,im,ic=mv_fix(fixp)
    add('MVSplat',scene,'released',rm,rc,0.0,0.0,'covariance')
    add('MVSplat',scene,'anchored-units-retrofit',fm,fc,im,ic,'covariance')
for scene,p in [('scene0','results/tokengs_gcg_scene0_2v.jsonl'),('scene1','results/tokengs_gcg_scene1_2v.jsonl')]:
    rm,rs,cm,cs,im,is_=tg(p)
    add('TokenGS',scene,'released',rm,rs,0.0,0.0,'radius')
    add('TokenGS',scene,'distance-canonicalize',cm,cs,im,is_,'radius')

out=ROOT/'results/consistency_frontier.csv'
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)
print(out)
for r in records: print(json.dumps(r,sort_keys=True))

# aggregate across two scenes per (model, method)
keys=sorted(set((r['model'],r['method']) for r in records))
agg=[]
for key in keys:
    rs=[r for r in records if (r['model'],r['method'])==key]
    row={'model':key[0],'method':key[1],
         'orbit_gcg_mean_geomean':geomean([r['orbit_gcg_mean'] for r in rs]),
         'orbit_gcg_shape_geomean':geomean([r['orbit_gcg_shape'] for r in rs]),
         'intervention_mean_rms':math.sqrt(sum(r['intervention_mean']**2 for r in rs)/len(rs)),
         'intervention_shape_rms':math.sqrt(sum(r['intervention_shape']**2 for r in rs)/len(rs))}
    agg.append(row); print('AGG',json.dumps(row,sort_keys=True))
with (ROOT/'results/consistency_frontier_agg.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=agg[0].keys()); w.writeheader(); w.writerows(agg)

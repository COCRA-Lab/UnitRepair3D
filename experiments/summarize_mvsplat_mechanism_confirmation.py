#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREREG=ROOT/'experiments'/'mvsplat_mechanism_confirmation_prereg.json'
MANIFEST=ROOT/'experiments'/'dl3dv_prevalence_manifest.json'
PARTIAL=ROOT/'results'/'mvsplat_mechanism_21scene'
PARENT=ROOT/'results'/'mvsplat_21scene'
OUT=ROOT/'results'/'mvsplat_mechanism_21scene_summary.json'


def desc(xs):
    xs=sorted(float(x) for x in xs); n=len(xs)
    def q(p):
        pos=(n-1)*p; lo=math.floor(pos); hi=math.ceil(pos); t=pos-lo
        return xs[lo]*(1-t)+xs[hi]*t
    return {'min':xs[0],'q25':q(.25),'median':statistics.median(xs),'q75':q(.75),'max':xs[-1],'mean':statistics.fmean(xs)}


def load_partial(mode,chunks,sha):
    out={}; hashes=set()
    for chunk in chunks:
        stem=chunk.removesuffix('.torch')
        p=PARTIAL/f'mvsplat_{mode}_{stem}.json'
        if not p.exists(): raise RuntimeError(f'missing {p}')
        d=json.loads(p.read_text()); hashes.add(d['metadata']['protocol_sha256'])
        for row in d['rows']:
            for scale,m in row['scales'].items():
                out[(row['scene'],float(scale))]={'scene':row['scene'],'chunk':row['chunk'],'scale':float(scale),**m}
    if hashes!={sha}: raise RuntimeError(f'{mode} protocol hashes {hashes} != {sha}')
    return out


def load_parent(mode,chunks):
    out={}
    for chunk in chunks:
        stem=chunk.removesuffix('.torch'); p=PARENT/f'mvsplat_{mode}_{stem}.json'; d=json.loads(p.read_text())
        for row in d['rows']:
            for scale,m in row['scales'].items():
                out[(row['scene'],float(scale))]={'scene':row['scene'],'scale':float(scale),**m}
    return out


def main():
    protocol=json.loads(PREREG.read_text()); sha=hashlib.sha256(PREREG.read_bytes()).hexdigest()
    chunks=[x['file'] for x in json.loads(MANIFEST.read_text())['chunks']]
    refiner=load_partial('refiner_only',chunks,sha); warp=load_partial('warp_only',chunks,sha)
    raw=load_parent('raw',chunks); full=load_parent('dimensional',chunks)
    keys=set(refiner)
    if not (keys==set(warp)==set(raw)==set(full)): raise RuntimeError('case mismatch')
    expected=protocol['num_scenes']*len(protocol['unit_scales'])
    if len(keys)!=expected: raise RuntimeError(f'expected {expected}, got {len(keys)}')
    th=protocol['confirmatory_thresholds']
    cases=[]
    for k in sorted(keys): cases.append({'scene':k[0],'scale':k[1],'refiner_only':refiner[k],'warp_only':warp[k],'raw':raw[k],'full':full[k]})
    scenes=sorted({c['scene'] for c in cases})
    checks={
      'refiner_depth_success':lambda c:c['refiner_only']['depth_rel_l2_after_undo']<th['refiner_only_depth_rel_l2_lt'],
      'refiner_rgb_success':lambda c:c['refiner_only']['rgb_mae_mean']<th['refiner_only_rgb_mae_lt'],
      'warp_depth_remains_failed':lambda c:c['warp_only']['depth_rel_l2_after_undo']>th['warp_only_depth_rel_l2_gt'],
      'warp_rgb_remains_failed':lambda c:c['warp_only']['rgb_mae_mean']>th['warp_only_rgb_mae_gt'],
    }
    confirm={}
    for name,pred in checks.items():
        confirm[name]={'case_success':sum(pred(c) for c in cases),'case_total':len(cases),
                       'scene_both_scales_success':sum(all(pred(c) for c in cases if c['scene']==s) for s in scenes),'scene_total':len(scenes)}
    def vals(mode,field):return [c[mode][field] for c in cases]
    fields=['depth_rel_l2_after_undo','means_rel_l2_after_undo','cov_rel_l2_after_undo','rgb_mae_mean']
    metrics={mode:{field:desc(vals(mode,field)) for field in fields} for mode in ['raw','warp_only','refiner_only','full']}
    ref_depth=vals('refiner_only','depth_rel_l2_after_undo'); full_depth=vals('full','depth_rel_l2_after_undo')
    ref_rgb=vals('refiner_only','rgb_mae_mean'); full_rgb=vals('full','rgb_mae_mean')
    warp_depth=vals('warp_only','depth_rel_l2_after_undo'); raw_depth=vals('raw','depth_rel_l2_after_undo')
    warp_rgb=vals('warp_only','rgb_mae_mean'); raw_rgb=vals('raw','rgb_mae_mean')
    result={
      'metadata':{'preregistration':str(PREREG.relative_to(ROOT)),'protocol_sha256':sha,'num_scenes':len(scenes),'num_cases':len(cases),'scales':protocol['unit_scales']},
      'confirmatory_checks':confirm,
      'metrics':metrics,
      'contrasts':{
        'median_refiner_over_full_depth_ratio':statistics.median(ref_depth)/statistics.median(full_depth),
        'median_refiner_over_full_rgb_ratio':statistics.median(ref_rgb)/statistics.median(full_rgb),
        'max_abs_refiner_minus_full_depth':max(abs(a-b) for a,b in zip(ref_depth,full_depth)),
        'median_warp_over_raw_depth_ratio':statistics.median(warp_depth)/statistics.median(raw_depth),
        'median_warp_over_raw_rgb_ratio':statistics.median(warp_rgb)/statistics.median(raw_rgb),
      },
      'cases':cases,
    }
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2)); print(f'RESULT_JSON={OUT}')

if __name__=='__main__': main()

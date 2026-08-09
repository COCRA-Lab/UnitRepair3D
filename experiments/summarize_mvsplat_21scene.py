#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "mvsplat_21scene_unit_gcg_prereg.json"
MANIFEST = ROOT / "experiments" / "dl3dv_prevalence_manifest.json"
RESULT_DIR = ROOT / "results" / "mvsplat_21scene"
OUTPUT = ROOT / "results" / "mvsplat_21scene_summary.json"


def desc(xs):
    xs = sorted(float(x) for x in xs)
    n = len(xs)
    def q(p):
        pos = (n - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        t = pos - lo
        return xs[lo] * (1 - t) + xs[hi] * t
    return {"min": xs[0], "q25": q(.25), "median": statistics.median(xs),
            "q75": q(.75), "max": xs[-1], "mean": statistics.fmean(xs)}


def wilson(success, total, z=1.959963984540054):
    p = success / total
    denom = 1 + z*z/total
    center = (p + z*z/(2*total)) / denom
    margin = z * math.sqrt((p*(1-p) + z*z/(4*total))/total) / denom
    return [center-margin, center+margin]


def load_mode(mode, chunks, expected_hash):
    out = {}
    hashes = set()
    for chunk in chunks:
        stem = chunk.removesuffix('.torch')
        p = RESULT_DIR / f"mvsplat_{mode}_{stem}.json"
        if not p.exists():
            raise RuntimeError(f"missing {p}")
        d = json.loads(p.read_text())
        hashes.add(d['metadata']['protocol_sha256'])
        for row in d['rows']:
            for scale, metrics in row['scales'].items():
                key = (row['scene'], float(scale))
                if key in out:
                    raise RuntimeError(f"duplicate {mode} case {key}")
                out[key] = {"scene": row['scene'], "chunk": row['chunk'],
                            "scale": float(scale), "native_unit_ratio_a": row['native_unit_ratio_a'],
                            **metrics}
    if hashes != {expected_hash}:
        raise RuntimeError(f"protocol hash mismatch in {mode}: {hashes}, expected={expected_hash}")
    return out


def main():
    prereg = json.loads(PREREG.read_text())
    expected_hash = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST.read_text())
    chunks = [x['file'] for x in manifest['chunks']]
    raw = load_mode('raw', chunks, expected_hash)
    dim = load_mode('dimensional', chunks, expected_hash)
    if set(raw) != set(dim):
        raise RuntimeError('raw/dimensional case mismatch')
    expected = prereg['num_scenes'] * len(prereg['unit_scales'])
    if len(raw) != expected:
        raise RuntimeError(f"expected {expected} cases, got {len(raw)}")

    cases=[]
    for key in sorted(raw):
        r,d=raw[key],dim[key]
        cases.append({"scene":r['scene'],"chunk":r['chunk'],"scale":r['scale'],"raw":r,"dimensional":d})
    scenes=sorted({x['scene'] for x in cases})
    th=prereg['thresholds']

    predicates={
        'raw_rgb_failure': lambda c: c['raw']['rgb_mae_mean'] > th['raw_rgb_failure_mae_gt'],
        'repair_rgb_success': lambda c: c['dimensional']['rgb_mae_mean'] < th['repair_rgb_success_mae_lt'],
        'repair_depth_success': lambda c: c['dimensional']['depth_rel_l2_after_undo'] < th['repair_depth_rel_l2_lt'],
        'repair_means_success': lambda c: c['dimensional']['means_rel_l2_after_undo'] < th['repair_means_rel_l2_lt'],
        'repair_cov_success': lambda c: c['dimensional']['cov_rel_l2_after_undo'] < th['repair_cov_rel_l2_lt'],
    }
    checks={}
    for name,pred in predicates.items():
        n=sum(pred(c) for c in cases)
        ns=sum(all(pred(c) for c in cases if c['scene']==s) for s in scenes)
        checks[name]={"case_success":n,"case_total":len(cases),"case_wilson95":wilson(n,len(cases)),
                      "scene_both_scales_success":ns,"scene_total":len(scenes),"scene_wilson95":wilson(ns,len(scenes))}

    def vals(mode, field): return [c[mode][field] for c in cases]
    raw_rgb=vals('raw','rgb_mae_mean'); dim_rgb=vals('dimensional','rgb_mae_mean')
    raw_depth=vals('raw','depth_rel_l2_after_undo'); dim_depth=vals('dimensional','depth_rel_l2_after_undo')
    raw_means=vals('raw','means_rel_l2_after_undo'); dim_means=vals('dimensional','means_rel_l2_after_undo')
    raw_cov=vals('raw','cov_rel_l2_after_undo'); dim_cov=vals('dimensional','cov_rel_l2_after_undo')
    result={
        'metadata':{'preregistration':str(PREREG.relative_to(ROOT)),'protocol_sha256':expected_hash,
                    'manifest':str(MANIFEST.relative_to(ROOT)),'num_scenes':len(scenes),'num_cases':len(cases),
                    'scales':prereg['unit_scales']},
        'confirmatory_checks':checks,
        'metrics':{
            'raw_rgb_mae':desc(raw_rgb),'dimensional_rgb_mae':desc(dim_rgb),
            'raw_depth_rel_l2':desc(raw_depth),'dimensional_depth_rel_l2':desc(dim_depth),
            'raw_means_rel_l2':desc(raw_means),'dimensional_means_rel_l2':desc(dim_means),
            'raw_cov_rel_l2':desc(raw_cov),'dimensional_cov_rel_l2':desc(dim_cov),
        },
        'contrasts':{
            'median_raw_to_repair_rgb_reduction':statistics.median(raw_rgb)/statistics.median(dim_rgb),
            'median_raw_to_repair_depth_reduction':statistics.median(raw_depth)/statistics.median(dim_depth),
            'median_raw_to_repair_means_reduction':statistics.median(raw_means)/statistics.median(dim_means),
            'median_raw_to_repair_cov_reduction':statistics.median(raw_cov)/statistics.median(dim_cov),
        },
        'cases':cases,
    }
    OUTPUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    print(f"RESULT_JSON={OUTPUT}")

if __name__=='__main__':
    main()

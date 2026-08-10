#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'experiments'/'native_quality_21scene_prereg.json'
LOCKED='ed1e428afae3b29cabf55497dbb903120f4b585d7370feda68aa53cb17cd8914'
R=ROOT/'results'/'native_quality_21scene'; OUT=ROOT/'results'/'native_quality_21scene_summary.json'
def stats(v): return {'min':min(v),'median':statistics.median(v),'mean':statistics.fmean(v),'max':max(v)}
def main():
    if hashlib.sha256(P.read_bytes()).hexdigest()!=LOCKED: raise RuntimeError('prereg changed')
    pre=json.loads(P.read_text()); chunks=[x['file'].removesuffix('.torch') for x in json.loads((ROOT/pre['scene_manifest']).read_text())['chunks']]
    models={}; scene_pairs=targets=0
    for model in ('depthsplat','mvsplat'):
        rows=[]
        for ch in chunks:
            path=R/f'{model}_{ch}.json'
            if not path.exists(): raise RuntimeError(f'missing {path}')
            x=json.loads(path.read_text())
            if x['metadata']['preregistration_sha256']!=LOCKED: raise RuntimeError(f'protocol mismatch {path}')
            rows+=x['rows']
        scenes=[r['scene'] for r in rows]
        if len(rows)!=21 or len(set(scenes))!=21: raise RuntimeError(f'{model} scene cardinality')
        pr=[]; pc=[]; sr=[]; sc=[]; model_exact=render_exact=psnr_exact=ssim_exact=0; max_render=0.0; nt=0
        for row in rows:
            a,b=row['raw_quality'],row['compiled_quality']
            if a['target_count']!=48 or b['target_count']!=48 or len(row['target_indices'])!=48: raise RuntimeError(f'target cardinality {model}/{row["scene"]}')
            nt+=48; pr += [float(x) for x in a['psnr_per_target']]; pc += [float(x) for x in b['psnr_per_target']]; sr += [float(x) for x in a['ssim_per_target']]; sc += [float(x) for x in b['ssim_per_target']]
            model_exact += bool(row['checks']['model_native_exact']); render_exact += bool(row['checks']['render_native_exact']); psnr_exact += bool(row['checks']['psnr_native_exact']); ssim_exact += bool(row['checks']['ssim_native_exact']); max_render=max(max_render,float(row['render_identity']['max_abs']))
        qid={'psnr_all_target_values_exact':pr==pc,'ssim_all_target_values_exact':sr==sc,'max_abs_psnr_difference':max(abs(a-b) for a,b in zip(pr,pc)),'max_abs_ssim_difference':max(abs(a-b) for a,b in zip(sr,sc))}
        m={'independent_scenes':len(rows),'non_context_target_images':nt,'scene_level_model_native_exact':{'pass':model_exact,'total':len(rows)},'scene_level_render_native_exact':{'pass':render_exact,'total':len(rows)},'scene_level_psnr_native_exact':{'pass':psnr_exact,'total':len(rows)},'scene_level_ssim_native_exact':{'pass':ssim_exact,'total':len(rows)},'render_max_abs_raw_vs_compiled':max_render,'raw_quality':{'psnr_db':stats(pr),'ssim':stats(sr)},'compiled_quality':{'psnr_db':stats(pc),'ssim':stats(sc)},'quality_identity':qid}
        m['all_pass']=nt==1008 and model_exact==render_exact==psnr_exact==ssim_exact==21 and max_render==0.0 and qid['psnr_all_target_values_exact'] and qid['ssim_all_target_values_exact'] and qid['max_abs_psnr_difference']==0.0 and qid['max_abs_ssim_difference']==0.0
        models[model]=m; scene_pairs+=len(rows); targets+=nt
    out={'metadata':{'preregistration':str(P.relative_to(ROOT)),'preregistration_sha256':LOCKED,'independent_physical_scenes':21,'models':2,'non_context_targets_per_scene':48,'lpips_in_gate':False,'lpips_reason':pre['metrics']['lpips_status'],'claim_boundary':pre['claim_boundary']},'models':models,'aggregate':{'model_scene_pairs':scene_pairs,'non_context_target_images_per_mode':targets,'paired_raw_plus_compiled_target_renders':targets*2}}
    out['all_pass']=scene_pairs==42 and targets==2016 and out['aggregate']['paired_raw_plus_compiled_target_renders']==4032 and all(x['all_pass'] for x in models.values())
    OUT.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
    if not out['all_pass']: raise SystemExit(1)
if __name__=='__main__': main()

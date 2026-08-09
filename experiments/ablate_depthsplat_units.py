"""Incremental ablation of the three dimensionful interfaces in DepthSplat."""
from __future__ import annotations
import json, torch
import run_depthsplat_gcg as H
from probe_depthsplat_dimensional_wrapper import GaugeState, DimensionalUpsampler, DimensionalGaussianAdapter, REF_INV_SPAN


def rel2(a,b):
    return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))


def install(enc,state,fix_residual:bool,fix_head_input:bool,fix_extent:bool):
    if fix_residual:
        enc.depth_predictor.upsampler=DimensionalUpsampler(enc.depth_predictor.upsampler,state).to(next(enc.parameters()).device)
    if fix_head_input:
        def prehook(module,inputs):
            x=inputs[0]; y=x.clone(); y[:,3:4]*=state.a; return (y,)
        enc.gaussian_regressor.register_forward_pre_hook(prehook)
    if fix_extent:
        enc.gaussian_adapter=DimensionalGaussianAdapter(enc.gaussian_adapter,state).to(next(enc.parameters()).device)


def main():
    dev=torch.device('cuda:0'); scene,c=H.load_context(0,2)
    variants=[
        ('raw',False,False,False),
        ('residual',True,False,False),
        ('residual+head_input',True,True,False),
        ('residual+head_input+extent',True,True,True),
    ]
    for name,fr,fh,fe in variants:
        enc=H.make_encoder(dev); state=GaugeState(); install(enc,state,fr,fh,fe)
        def run(x):
            state.a=float((1.0/x['near']-1.0/x['far']).mean())/REF_INV_SPAN
            with torch.inference_mode(): return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])
        ref=run(c)
        for s in [0.8,1.25]:
            out=run(H.transform(c,s)); sm=H.summarize(ref,out,s,(0,0,0))
            print(json.dumps({'variant':name,'scale':s,'depth_rel_l2':sm['depth_rel_l2_after_undo'],'means_rel_l2':sm['means_rel_l2_after_undo'],'cov_rel_l2':sm['cov_rel_l2_after_undo'],'opacity_rel_l2':sm['opacity_rel_l2'],'harmonics_rel_l2':sm['harmonics_rel_l2'],'extent_ratio_vs_ideal':sm['raw_extent_ratio_rel_to_ideal_median']},sort_keys=True),flush=True)
        del enc; torch.cuda.empty_cache()
if __name__=='__main__': main()

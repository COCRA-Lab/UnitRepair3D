"""Separate unit-orbit equivariance from checkpoint-unit calibration.

A biased external reference unit should not destroy equivariance: the ratio a
still transforms as 1/s along the whole orbit. It should, however, move the
checkpoint away from its original operating point (intervention drift).
"""
from __future__ import annotations
import json, torch
import run_depthsplat_gcg as H
from probe_depthsplat_dimensional_wrapper import GaugeState, DimensionalUpsampler, DimensionalGaussianAdapter, REF_INV_SPAN

def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def install(enc,state):
    enc.depth_predictor.upsampler=DimensionalUpsampler(enc.depth_predictor.upsampler,state).to(next(enc.parameters()).device)
    enc.gaussian_adapter=DimensionalGaussianAdapter(enc.gaussian_adapter,state).to(next(enc.parameters()).device)
    def prehook(module,inputs):
        x=inputs[0]; y=x.clone(); y[:,3:4]*=state.a; return (y,)
    enc.gaussian_regressor.register_forward_pre_hook(prehook)
def main():
    dev=torch.device('cuda:0'); scene,c=H.load_context(0,2)
    raw=H.make_encoder(dev)
    with torch.inference_mode(): raw_ref=raw(H.todev(c,dev),global_step=0,deterministic=True,scene_names=[scene])
    del raw; torch.cuda.empty_cache()
    for bias in [0.5,0.8,1.0,1.25,2.0]:
        enc=H.make_encoder(dev); st=GaugeState(); install(enc,st)
        def run(x):
            current=float((1/x['near']-1/x['far']).mean())
            # bias multiplies the assumed reference inverse-length span.
            st.a=current/(REF_INV_SPAN*bias)
            with torch.inference_mode(): return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])
        ref=run(c)
        intervention={'depth':rel2(ref['depths'],raw_ref['depths']),'means':rel2(ref['gaussians'].means,raw_ref['gaussians'].means),'cov':rel2(ref['gaussians'].covariances,raw_ref['gaussians'].covariances)}
        gcgs=[]
        for s in [0.8,1.25]:
            out=run(H.transform(c,s)); sm=H.summarize(ref,out,s,(0,0,0)); gcgs.append(sm)
        print(json.dumps({'reference_invspan_bias':bias,'a_at_original':1/bias,'intervention':intervention,
          'orbit_mean_gcg_geomean':float((gcgs[0]['means_rel_l2_after_undo']*gcgs[1]['means_rel_l2_after_undo'])**0.5),
          'orbit_cov_gcg_geomean':float((gcgs[0]['cov_rel_l2_after_undo']*gcgs[1]['cov_rel_l2_after_undo'])**0.5)},sort_keys=True),flush=True)
        del enc; torch.cuda.empty_cache()
if __name__=='__main__': main()

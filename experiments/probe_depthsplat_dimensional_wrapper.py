from __future__ import annotations
import argparse, json, torch
import torch.nn as nn
import run_depthsplat_gcg as H

REF_INV_SPAN = 1.0/0.5 - 1.0/200.0

class GaugeState:
    a: float = 1.0  # inverse-length unit ratio: current/reference = 1/s

class DimensionalUpsampler(nn.Module):
    def __init__(self, base, state): super().__init__(); self.base=base; self.state=state
    def forward(self, mono_intermediate_features, cnn_features=None, mv_features=None, depth=None, **kwargs):
        a=self.state.a
        # Present inverse depth in the checkpoint's reference unit; re-homogenize residual to L^-1.
        r=self.base(mono_intermediate_features,cnn_features=cnn_features,mv_features=mv_features,depth=depth/a,**kwargs)
        return r*a

class DimensionalGaussianAdapter(nn.Module):
    def __init__(self, base, state): super().__init__(); self.base=base; self.state=state; self.d_in=base.d_in
    def forward(self,*args,**kwargs):
        g=self.base(*args,**kwargs); a=self.state.a
        # Released DepthSplat predicts extent in checkpoint units (L^1), so covariance is re-homogenized to L^2.
        return type(g)(means=g.means,covariances=g.covariances/(a*a),scales=g.scales/a,rotations=g.rotations,harmonics=g.harmonics,opacities=g.opacities)

def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,default=0); ap.add_argument('--views',type=int,default=2,choices=[2,4,6]); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--scales',type=float,nargs='*',default=[0.8,1.25,0.3,3.0]); a=ap.parse_args()
    dev=torch.device(a.device); scene,c=H.load_context(a.scene_index,a.views); enc=H.make_encoder(dev)
    def rawrun(x):
        with torch.inference_mode(): return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])
    baseline=rawrun(c)
    state=GaugeState(); enc.depth_predictor.upsampler=DimensionalUpsampler(enc.depth_predictor.upsampler,state).to(dev); enc.gaussian_adapter=DimensionalGaussianAdapter(enc.gaussian_adapter,state).to(dev)
    def prehook(module,inputs):
        x=inputs[0]; y=x.clone(); y[:,3:4]*=state.a; return (y,)
    enc.gaussian_regressor.register_forward_pre_hook(prehook)
    def run(x):
        invspan=float((1.0/x['near']-1.0/x['far']).mean()); state.a=invspan/REF_INV_SPAN
        with torch.inference_mode(): return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])
    wrapped_ref=run(c)
    print(json.dumps({'kind':'identity_preservation','depth_rel_l2':rel2(wrapped_ref['depths'],baseline['depths']),'means_rel_l2':rel2(wrapped_ref['gaussians'].means,baseline['gaussians'].means),'cov_rel_l2':rel2(wrapped_ref['gaussians'].covariances,baseline['gaussians'].covariances),'opacity_rel_l2':rel2(wrapped_ref['gaussians'].opacities,baseline['gaussians'].opacities),'harmonics_rel_l2':rel2(wrapped_ref['gaussians'].harmonics,baseline['gaussians'].harmonics)},sort_keys=True),flush=True)
    for s in a.scales:
        out=run(H.transform(c,s)); sm=H.summarize(wrapped_ref,out,s,(0,0,0)); print(json.dumps({'kind':'scale','scale':s,'gauge_a':state.a,**sm},sort_keys=True),flush=True)
if __name__=='__main__': main()

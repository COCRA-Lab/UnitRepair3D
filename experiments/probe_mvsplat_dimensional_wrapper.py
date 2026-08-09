from __future__ import annotations
import argparse, json, torch
import run_mvsplat_gcg as H
REF_INV_SPAN=1.0/0.5-1.0/200.0
class State: a=1.0
def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,default=0); ap.add_argument('--views',type=int,default=2,choices=[2,4,6]); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--scales',type=float,nargs='*',default=[0.8,1.25,0.3,3.0]); a=ap.parse_args()
    dev=torch.device(a.device); scene,c=H.load_context(a.scene_index,a.views); enc=H.make_encoder(dev,a.views); st=State()
    def run0(x):
        dump={}
        with torch.inference_mode(): g=enc(H.todev(x,dev),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene])
        return g,dump['depth']
    gbase,dbase=run0(c)
    # refine_unet input = [RGB(3), projected features(32), disparity(1), pdf_max(1)]
    def refine_prehook(module,inputs):
        x=inputs[0]; y=x.clone(); y[:,35:36]/=st.a; return (y,)
    def disparity_hook(module,inputs,out):
        y=out.clone(); y[:,0:1]*=st.a; return y
    enc.depth_predictor.refine_unet.register_forward_pre_hook(refine_prehook)
    enc.depth_predictor.to_disparity.register_forward_hook(disparity_hook)
    def run(x):
        st.a=float((1.0/x['near']-1.0/x['far']).mean())/REF_INV_SPAN
        dump={}
        with torch.inference_mode(): g=enc(H.todev(x,dev),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene])
        return g,dump['depth']
    g0,d0=run(c)
    print(json.dumps({'kind':'identity_preservation','depth_rel_l2':rel2(d0,dbase),'means_rel_l2':rel2(g0.means,gbase.means),'cov_rel_l2':rel2(g0.covariances,gbase.covariances),'opacity_rel_l2':rel2(g0.opacities,gbase.opacities),'harmonics_rel_l2':rel2(g0.harmonics,gbase.harmonics)},sort_keys=True),flush=True)
    for s in a.scales:
        g,d=run(H.transform(c,s)); print(json.dumps({'kind':'scale','scale':s,'gauge_a':st.a,'depth_rel_l2_after_undo':rel2(d/s,d0),'means_rel_l2_after_undo':rel2(g.means/s,g0.means),'cov_rel_l2_after_undo':rel2(g.covariances/(s*s),g0.covariances),'opacity_rel_l2':rel2(g.opacities,g0.opacities),'harmonics_rel_l2':rel2(g.harmonics,g0.harmonics)},sort_keys=True),flush=True)
if __name__=='__main__': main()

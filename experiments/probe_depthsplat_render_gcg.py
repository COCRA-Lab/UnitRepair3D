from __future__ import annotations
import argparse, json, math, torch
import run_depthsplat_gcg as H
from probe_depthsplat_dimensional_wrapper import GaugeState, DimensionalUpsampler, DimensionalGaussianAdapter, REF_INV_SPAN
from src.model.decoder.cuda_splatting import render_cuda

def psnr(a,b):
    mse=(a-b).square().mean().clamp_min(1e-12); return float(-10*torch.log10(mse))
def mae(a,b): return float((a-b).abs().mean())
def load_target(scene_index=0,views=2):
    root=H.DS/'datasets/dl3dv_960p_test_subset/test'; idx=json.load(open(root/'index.json')); scene=list(idx)[scene_index]; ex=torch.load(root/idx[scene],map_location='cpu')[0]
    ev=json.load(open(H.DS/f'assets/dl3dv_start_0_distance_50_ctx_{views}v_video_0_50.json')); ctx=set(ev[scene]['context']); targets=ev[scene]['target']; mid=len(targets)//2
    order=sorted(range(len(targets)),key=lambda i:abs(i-mid)); tid=next(targets[i] for i in order if targets[i] not in ctx)
    c2w,K=H.convert_poses(ex['cameras']); img=H.decode(ex['images'][int(tid)])[None]; img,Kt=H.rescale_and_crop(img,K[tid:tid+1],(256,448),depths=None)
    return {'index':int(tid),'image':img,'extrinsics':c2w[tid:tid+1],'intrinsics':Kt,'near':torch.tensor([.5]),'far':torch.tensor([200.])}
def scale_target(t,s):
    o={k:(v.clone() if torch.is_tensor(v) else v) for k,v in t.items()}; o['extrinsics'][...,:3,3]*=s; o['near']*=s; o['far']*=s; return o
def render(g,t,dev):
    return render_cuda(t['extrinsics'].to(dev),t['intrinsics'].to(dev),t['near'].to(dev),t['far'].to(dev),(256,448),torch.zeros(1,3,device=dev),g.means,g.covariances,g.harmonics,g.opacities,scale_invariant=True,use_sh=True)
def install_dimensional(enc,state):
    enc.depth_predictor.upsampler=DimensionalUpsampler(enc.depth_predictor.upsampler,state).to(next(enc.parameters()).device)
    enc.gaussian_adapter=DimensionalGaussianAdapter(enc.gaussian_adapter,state).to(next(enc.parameters()).device)
    def prehook(module,inputs):
        x=inputs[0]; y=x.clone(); y[:,3:4]*=state.a; return (y,)
    enc.gaussian_regressor.register_forward_pre_hook(prehook)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,default=0); ap.add_argument('--views',type=int,default=2,choices=[2,4,6]); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--scales',type=float,nargs='*',default=[0.8,1.25,0.3,3.0]); a=ap.parse_args()
    dev=torch.device(a.device); scene,c=H.load_context(a.scene_index,a.views); t=load_target(a.scene_index,a.views)
    enc=H.make_encoder(dev)
    def run_raw(x):
        with torch.inference_mode(): return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])['gaussians']
    g0=run_raw(c); im0=render(g0,t,dev); print(json.dumps({'kind':'reference','target_index':t['index'],'nvs_psnr_to_gt':psnr(im0.clamp(0,1),t['image'].to(dev))}),flush=True)
    for s in a.scales:
        g=run_raw(H.transform(c,s)); im=render(g,scale_target(t,s),dev); print(json.dumps({'kind':'raw','scale':s,'render_psnr_to_reference':psnr(im,im0),'render_mae_to_reference':mae(im,im0)}),flush=True)
    del enc,g0; torch.cuda.empty_cache()
    enc=H.make_encoder(dev); state=GaugeState(); install_dimensional(enc,state)
    def run_dim(x):
        state.a=float((1.0/x['near']-1.0/x['far']).mean())/REF_INV_SPAN
        with torch.inference_mode(): return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])['gaussians']
    gw0=run_dim(c); iw0=render(gw0,t,dev); print(json.dumps({'kind':'dimensional_identity_render','psnr_to_raw_reference':psnr(iw0,im0),'mae_to_raw_reference':mae(iw0,im0)}),flush=True)
    for s in a.scales:
        g=run_dim(H.transform(c,s)); im=render(g,scale_target(t,s),dev); print(json.dumps({'kind':'dimensional','scale':s,'render_psnr_to_reference':psnr(im,iw0),'render_mae_to_reference':mae(im,iw0)}),flush=True)
if __name__=='__main__': main()

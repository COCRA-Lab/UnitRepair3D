"""Encoder-only Gauge Consistency Gap probe for an official DepthSplat checkpoint."""
from __future__ import annotations
import argparse, json, sys
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
ROOT=Path(__file__).resolve().parents[1]; DS=ROOT/'third_party/depthsplat'; DINO=ROOT/'third_party/dinov2'
sys.path.insert(0,str(DS))
_orig_hub_load=torch.hub.load
def _local_hub_load(repo, model, *args, **kwargs):
    if repo=='facebookresearch/dinov2': return _orig_hub_load(str(DINO),model,source='local',pretrained=False)
    return _orig_hub_load(repo,model,*args,**kwargs)
torch.hub.load=_local_hub_load
from src.dataset.shims.crop_shim import rescale_and_crop
from src.model.encoder.encoder_depthsplat import EncoderDepthSplat, EncoderDepthSplatCfg
from src.model.encoder.common.gaussian_adapter import GaussianAdapterCfg
from src.model.encoder.visualization.encoder_visualizer_depthsplat_cfg import EncoderVisualizerDepthSplatCfg

def make_encoder(device):
    cfg=EncoderDepthSplatCfg(name='depthsplat',d_feature=128,num_depth_candidates=128,num_surfaces=1,
      visualizer=EncoderVisualizerDepthSplatCfg(8,256,False),
      gaussian_adapter=GaussianAdapterCfg(1e-10,3.0,2),gaussians_per_pixel=1,unimatch_weights_path=None,
      downscale_factor=4,shim_patch_size=16,multiview_trans_attn_split=2,costvolume_unet_feat_dim=128,
      costvolume_unet_channel_mult=[1,1,1],costvolume_unet_attn_res=[4],depth_unet_feat_dim=32,
      depth_unet_attn_res=[16],depth_unet_channel_mult=[1,1,1,1,1],num_scales=2,upsample_factor=4,
      lowest_feature_resolution=8,depth_unet_channels=128,grid_sample_disable_cudnn=False,
      large_gaussian_head=False,color_large_unet=False,init_sh_input_img=True,feature_upsampler_channels=64,
      gaussian_regressor_channels=64,supervise_intermediate_depth=False,return_depth=True,train_depth_only=False,
      monodepth_vit_type='vitb',local_mv_match=2)
    enc=EncoderDepthSplat(cfg)
    ck=torch.load(DS/'pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth',map_location='cpu')['state_dict']
    sd={k[8:]:v for k,v in ck.items() if k.startswith('encoder.')}
    missing,unexpected=enc.load_state_dict(sd,strict=False)
    if missing or unexpected: raise RuntimeError((missing,unexpected))
    return enc.eval().to(device)

def decode(x): return pil_to_tensor(Image.open(BytesIO(x.numpy().tobytes())).convert('RGB')).float()/255.
def convert_poses(p):
    b=p.shape[0]; K=torch.eye(3).repeat(b,1,1); fx,fy,cx,cy=p[:,:4].T
    K[:,0,0]=fx; K[:,1,1]=fy; K[:,0,2]=cx; K[:,1,2]=cy
    w2c=torch.eye(4).repeat(b,1,1); w2c[:,:3]=p[:,6:].reshape(b,3,4)
    return torch.linalg.inv(w2c),K

def load_context(scene_index,views):
    root=DS/'datasets/dl3dv_960p_test_subset/test'; idx=json.load(open(root/'index.json')); scene=list(idx)[scene_index]
    ex=torch.load(root/idx[scene],map_location='cpu')[0]
    ev=json.load(open(DS/f'assets/dl3dv_start_0_distance_50_ctx_{views}v_video_0_50.json'))
    inds=torch.tensor(ev[scene]['context'])
    c2w,K=convert_poses(ex['cameras']); imgs=torch.stack([decode(ex['images'][int(i)]) for i in inds])
    imgs,K=rescale_and_crop(imgs,K[inds],(256,448),depths=None)
    return scene,{'image':imgs[None],'intrinsics':K[None],'extrinsics':c2w[inds][None],
      'near':torch.full((1,len(inds)),.5),'far':torch.full((1,len(inds)),200.),'index':inds[None]}

def transform(c,scale=1.,t=(0.,0.,0.)):
    o={k:(v.clone() if torch.is_tensor(v) else v) for k,v in c.items()}; tt=torch.tensor(t,dtype=o['extrinsics'].dtype)
    o['extrinsics'][...,:3,3]=o['extrinsics'][...,:3,3]*scale+tt; o['near']*=scale; o['far']*=scale; return o
def todev(c,d): return {k:(v.to(d) if torch.is_tensor(v) else v) for k,v in c.items()}
def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def rel1(a,b): return float((a-b).abs().mean()/b.abs().mean().clamp_min(1e-12))
def summarize(ref,got,s,t):
    d0=ref['depths']; d1=got['depths']/s; g0=ref['gaussians']; g1=got['gaussians']; tt=torch.tensor(t,device=g1.means.device)
    m1=(g1.means-tt)/s; c1=g1.covariances/(s*s)
    e0=torch.sqrt(torch.diagonal(g0.covariances,dim1=-2,dim2=-1).sum(-1).clamp_min(1e-20)); e1=torch.sqrt(torch.diagonal(g1.covariances,dim1=-2,dim2=-1).sum(-1).clamp_min(1e-20)); ratio=e1/e0.clamp_min(1e-12)
    return {'depth_rel_l1_after_undo':rel1(d1,d0),'depth_rel_l2_after_undo':rel2(d1,d0),'depth_max_abs_after_undo':float((d1-d0).abs().max()),
      'means_rel_l2_after_undo':rel2(m1,g0.means),'cov_rel_l2_after_undo':rel2(c1,g0.covariances),
      'opacity_rel_l2':rel2(g1.opacities,g0.opacities),'harmonics_rel_l2':rel2(g1.harmonics,g0.harmonics),
      'raw_extent_ratio_mean':float(ratio.mean()),'raw_extent_ratio_median':float(ratio.median()),'ideal_raw_extent_ratio':s,'raw_extent_ratio_rel_to_ideal_median':float(ratio.median()/s)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,default=0); ap.add_argument('--views',type=int,default=2,choices=[2,4,6]); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--scales',type=float,nargs='*',default=[.3,3.]); a=ap.parse_args()
    torch.manual_seed(0); torch.set_float32_matmul_precision('high'); dev=torch.device(a.device); scene,c=load_context(a.scene_index,a.views); enc=make_encoder(dev)
    def run(x):
        with torch.inference_mode(): return enc(todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])
    print(json.dumps({'event':'setup','scene':scene,'views':a.views,'indices':c['index'].tolist(),'camera_center_norms':c['extrinsics'][0,:,:3,3].norm(dim=-1).tolist()}),flush=True)
    ref=run(c); t=(5.,-3.,2.); out=run(transform(c,1.,t)); print(json.dumps({'event':'result','kind':'translation','scale':1.,'translation':t,**summarize(ref,out,1.,t)},sort_keys=True),flush=True)
    for s in a.scales:
        out=run(transform(c,s)); print(json.dumps({'event':'result','kind':'scale','scale':s,'translation':[0,0,0],**summarize(ref,out,s,(0,0,0))},sort_keys=True),flush=True)
if __name__=='__main__': main()

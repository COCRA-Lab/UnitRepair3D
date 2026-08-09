from __future__ import annotations
import argparse, json, sys
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]; MV=ROOT/'third_party/mvsplat'; DS=ROOT/'third_party/depthsplat'
sys.path.insert(0,str(MV))
from src.global_cfg import set_cfg
from src.model.encoder.encoder_costvolume import EncoderCostVolume, EncoderCostVolumeCfg, OpacityMappingCfg
from src.model.encoder.common.gaussian_adapter import GaussianAdapterCfg
from src.model.encoder.visualization.encoder_visualizer_costvolume_cfg import EncoderVisualizerCostVolumeCfg
from src.dataset.shims.crop_shim import rescale_and_crop

def make_encoder(device,views):
    set_cfg(OmegaConf.create({'mode':'test','dataset':{'view_sampler':{'num_context_views':views}}}))
    cfg=EncoderCostVolumeCfg(name='costvolume',d_feature=128,num_depth_candidates=128,num_surfaces=1,
      visualizer=EncoderVisualizerCostVolumeCfg(8,256,False),gaussian_adapter=GaussianAdapterCfg(.5,15.,4),
      opacity_mapping=OpacityMappingCfg(0.,0.,1),gaussians_per_pixel=1,unimatch_weights_path=None,downscale_factor=4,
      shim_patch_size=4,multiview_trans_attn_split=2,costvolume_unet_feat_dim=128,costvolume_unet_channel_mult=[1,1,1],
      costvolume_unet_attn_res=[4],depth_unet_feat_dim=32,depth_unet_attn_res=[16],depth_unet_channel_mult=[1,1,1,1,1],
      wo_depth_refine=False,wo_cost_volume=False,wo_backbone_cross_attn=False,wo_cost_volume_refine=False,use_epipolar_trans=False)
    enc=EncoderCostVolume(cfg)
    ck=torch.load(MV/'pretrained/mvsplat-dl3dv-256x448-randview2_6-089e6ce7.pth',map_location='cpu')['state_dict']
    sd={k[8:]:v for k,v in ck.items() if k.startswith('encoder.')}; m,u=enc.load_state_dict(sd,strict=False)
    if m or u: raise RuntimeError((m,u))
    return enc.eval().to(device)

def decode(x): return pil_to_tensor(Image.open(BytesIO(x.numpy().tobytes())).convert('RGB')).float()/255.
def convert_poses(p):
    b=p.shape[0]; K=torch.eye(3).repeat(b,1,1); fx,fy,cx,cy=p[:,:4].T; K[:,0,0]=fx; K[:,1,1]=fy; K[:,0,2]=cx; K[:,1,2]=cy
    w2c=torch.eye(4).repeat(b,1,1); w2c[:,:3]=p[:,6:].reshape(b,3,4); return torch.linalg.inv(w2c),K
def load_context(scene_index,views):
    root=DS/'datasets/dl3dv_960p_test_subset/test'; idx=json.load(open(root/'index.json')); scene=list(idx)[scene_index]; ex=torch.load(root/idx[scene],map_location='cpu')[0]
    ev=json.load(open(DS/f'assets/dl3dv_start_0_distance_50_ctx_{views}v_video_0_50.json')); inds=torch.tensor(ev[scene]['context'])
    c2w,K=convert_poses(ex['cameras']); imgs=torch.stack([decode(ex['images'][int(i)]) for i in inds]); imgs,K=rescale_and_crop(imgs,K[inds],(256,448))
    return scene,{'image':imgs[None],'intrinsics':K[None],'extrinsics':c2w[inds][None],'near':torch.full((1,len(inds)),.5),'far':torch.full((1,len(inds)),200.),'index':inds[None]}
def transform(c,s=1.,t=(0.,0.,0.)):
    o={k:(v.clone() if torch.is_tensor(v) else v) for k,v in c.items()}; tt=torch.tensor(t,dtype=o['extrinsics'].dtype); o['extrinsics'][...,:3,3]=o['extrinsics'][...,:3,3]*s+tt; o['near']*=s; o['far']*=s; return o
def todev(c,d): return {k:(v.to(d) if torch.is_tensor(v) else v) for k,v in c.items()}
def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def rel1(a,b): return float((a-b).abs().mean()/b.abs().mean().clamp_min(1e-12))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,default=0); ap.add_argument('--views',type=int,default=2); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--scales',type=float,nargs='*',default=[.8,1.25]); a=ap.parse_args()
    dev=torch.device(a.device); scene,c=load_context(a.scene_index,a.views); enc=make_encoder(dev,a.views)
    def run(x):
        dump={}
        with torch.inference_mode(): g=enc(todev(x,dev),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene])
        return {'gaussians':g,'depths':dump['depth']}
    ref=run(c); print(json.dumps({'event':'setup','scene':scene,'views':a.views,'indices':c['index'].tolist()}),flush=True)
    tests=[('translation',1.,(5.,-3.,2.))]+[('scale',s,(0.,0.,0.)) for s in a.scales]
    for kind,s,t in tests:
        out=run(transform(c,s,t)); d0=ref['depths']; d1=out['depths']/s; g0=ref['gaussians']; g1=out['gaussians']; tt=torch.tensor(t,device=g1.means.device)
        m1=(g1.means-tt)/s; c1=g1.covariances/(s*s); e0=torch.sqrt(torch.diagonal(g0.covariances,dim1=-2,dim2=-1).sum(-1).clamp_min(1e-20)); e1=torch.sqrt(torch.diagonal(g1.covariances,dim1=-2,dim2=-1).sum(-1).clamp_min(1e-20)); r=e1/e0.clamp_min(1e-12)
        print(json.dumps({'event':'result','kind':kind,'scale':s,'depth_rel_l1_after_undo':rel1(d1,d0),'depth_rel_l2_after_undo':rel2(d1,d0),'means_rel_l2_after_undo':rel2(m1,g0.means),'cov_rel_l2_after_undo':rel2(c1,g0.covariances),'opacity_rel_l2':rel2(g1.opacities,g0.opacities),'harmonics_rel_l2':rel2(g1.harmonics,g0.harmonics),'raw_extent_ratio_median':float(r.median()),'raw_extent_ratio_rel_to_ideal_median':float(r.median()/s)},sort_keys=True),flush=True)
if __name__=='__main__': main()

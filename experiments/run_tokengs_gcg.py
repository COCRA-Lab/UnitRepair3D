"""Primitive-space unit-orbit probe for the official TokenGS CVPR'26 checkpoint.

The harness reproduces TokenGS' own static-DL3DV preprocessing relevant to the
encoder: center/max crop, ImageNet normalization, mean-camera pose
normalization, and the released fixed scene scale 0.15. It compares that
released `constant` scale mode to TokenGS' existing `distance` canonicalization
as a no-retraining control.
"""
from __future__ import annotations
import argparse, json, sys, types
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT=Path(__file__).resolve().parents[1]; TG=ROOT/'third_party/tokengs'; DS=ROOT/'third_party/depthsplat'
# Primitive-only inference never calls fused SSIM, but TokenGS imports the CUDA
# extension eagerly through its rendering package.
_stub=types.ModuleType('fused_ssim_cuda')
def _unused(*a,**k): raise RuntimeError('fused_ssim_cuda stub called in primitive-only probe')
_stub.fusedssim=_unused; _stub.fusedssim_backward=_unused; sys.modules['fused_ssim_cuda']=_stub
sys.path.insert(0,str(TG))
from safetensors.torch import load_file
from tokengs.options import config_defaults
from tokengs.models import model_registry
from tokengs.models.input_types import ModelInputEncoder, ModelInputDecoder
from tokengs.utils.data import ImageTransform, ray_condition


def decode(x): return pil_to_tensor(Image.open(BytesIO(x.numpy().tobytes())).convert('RGB')).float()/255.
def convert_poses(p):
    b=p.shape[0]; w2c=torch.eye(4).repeat(b,1,1); w2c[:,:3]=p[:,6:].reshape(b,3,4)
    return torch.linalg.inv(w2c)

def load_raw(scene_index=0,views=2):
    root=DS/'datasets/dl3dv_960p_test_subset/test'; idx=json.load(open(root/'index.json')); scene=list(idx)[scene_index]; ex=torch.load(root/idx[scene],map_location='cpu')[0]
    ev=json.load(open(DS/f'assets/dl3dv_start_0_distance_50_ctx_{views}v_video_0_50.json')); inds=torch.tensor(ev[scene]['context'])
    imgs=torch.stack([decode(ex['images'][int(i)]) for i in inds]); H,W=imgs.shape[-2:]
    p=ex['cameras'][inds]; fx,fy,cx,cy=p[:,:4].T
    K=torch.stack([fx*W,fy*H,cx*W,cy*H],dim=-1)
    c2w=convert_poses(ex['cameras'])[inds]
    return scene,inds,imgs,K,c2w

def mean_cam_normalize(c2ws):
    position_avg=c2ws[:,:3,3].mean(0); forward_avg=torch.nn.functional.normalize(c2ws[:,:3,2].mean(0),dim=0)
    down_avg=c2ws[:,:3,1].mean(0); down_avg=torch.nn.functional.normalize(down_avg-down_avg.dot(forward_avg)*forward_avg,dim=0)
    right_avg=torch.cross(down_avg,forward_avg,dim=0); pos_avg=torch.stack([right_avg,down_avg,forward_avg,position_avg],dim=1)
    pos_avg=torch.cat([pos_avg,torch.tensor([[0,0,0,1]],dtype=c2ws.dtype)],dim=0)
    return torch.inverse(pos_avg).unsqueeze(0)@c2ws

def prepare(imgs,K,c2w,mode='constant'):
    tf=ImageTransform(crop_size=(256,448),sample_size=(256,448),max_crop=True)
    imgs,shift,scale,_=tf.preprocess_images(imgs)
    K=torch.stack([K[:,0]*scale[0],K[:,1]*scale[1],(K[:,2]+shift[0])*scale[0],(K[:,3]+shift[1])*scale[1]],dim=-1)
    c2w=mean_cam_normalize(c2w)
    if mode=='constant': factor=0.15
    elif mode=='distance':
        dist=torch.norm(c2w[:,:3,3]-c2w[0:1,:3,3],dim=1).max().clamp_min(1e-6); factor=float(0.15/dist)
    else: raise ValueError(mode)
    c2w=c2w.clone(); c2w[:,:3,3]*=factor
    plucker,ro,rd=ray_condition(K[None],c2w[None],256,448,device=K.device)
    mean=torch.tensor([0.485,0.456,0.406])[:,None,None]; std=torch.tensor([0.229,0.224,0.225])[:,None,None]
    norm=(imgs-mean)/std
    enc=ModelInputEncoder(images_rgb=norm[None],plucker=plucker[None],rays_os=ro[None],rays_ds=rd[None],intrinsics_input=K[None],cam_to_world_input=c2w[None],images_rgb_unnormalized=imgs[None])
    dec=ModelInputDecoder(time_embedding_target=None,cam_view=None,intrinsics=None)
    return enc,dec,{'factor':factor,'camera_rms':float(torch.sqrt((c2w[:,:3,3]-c2w[:,:3,3].mean(0)).square().sum(-1).mean()))}

def make_model(device):
    opt=config_defaults['eval_dl3dv_latent_2view_ssim']; model=model_registry[opt.model_type](opt)
    ck=load_file(str(TG/'checkpoints_26.06/dl3dv_latent_2v_ssim.safetensors'),device='cpu')
    m,u=model.load_state_dict(ck,strict=False)
    if m or u: raise RuntimeError((m,u))
    del ck
    return model.eval().to(device)
def mv(x,d):
    for k,v in vars(x).items():
        if torch.is_tensor(v): setattr(x,k,v.to(d))
    return x
def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def summarize(g0,g1,s,undo=True):
    means0=g0[...,:3]; scales0=g0[...,4:7]; means1=g1[...,:3]; scales1=g1[...,4:7]
    if undo: means1=means1/s; scales1=scales1/s
    return {'means_rel_l2':rel2(means1,means0),'scales_rel_l2':rel2(scales1,scales0),'opacity_rel_l2':rel2(g1[...,3:4],g0[...,3:4]),'rgb_rel_l2':rel2(g1[...,11:14],g0[...,11:14]),'raw_mean_norm_ratio':float(g1[...,:3].norm(dim=-1).mean()/means0.norm(dim=-1).mean()),'raw_scale_median_ratio':float(g1[...,4:7].median()/scales0.median())}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene-index',type=int,default=0); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--scales',type=float,nargs='*',default=[0.8,1.25,0.01,100.]); a=ap.parse_args(); dev=torch.device(a.device)
    scene,inds,imgs,K,c2w=load_raw(a.scene_index,2); model=make_model(dev)
    def run(cams,mode):
        enc,dec,meta=prepare(imgs,K,cams,mode); enc=mv(enc,dev); dec=mv(dec,dev)
        with torch.inference_mode(): latent=model.forward_encoder(enc); g=model.forward_decoder(latent,dec)
        return g,meta
    g0,meta0=run(c2w,'constant'); gd0,metad0=run(c2w,'distance')
    print(json.dumps({'event':'setup','scene':scene,'indices':inds.tolist(),'constant_meta':meta0,'distance_meta':metad0,'distance_intervention':summarize(g0,gd0,1.,undo=False)},sort_keys=True),flush=True)
    # global translation should disappear in mean-camera normalization
    ct=c2w.clone(); ct[:,:3,3]+=torch.tensor([5.,-3.,2.]); gt,_=run(ct,'constant')
    print(json.dumps({'event':'translation','constant':summarize(g0,gt,1.,undo=False)},sort_keys=True),flush=True)
    for s in a.scales:
        cs=c2w.clone(); cs[:,:3,3]*=s
        g,_=run(cs,'constant'); gd,_=run(cs,'distance')
        # constant mode retains external scale in normalized cameras, so ideal external-coordinate law is L^1.
        # distance mode canonicalizes the scale away; compare in its internal canonical gauge without divide-by-s.
        print(json.dumps({'event':'scale','scale':s,'constant_after_external_undo':summarize(g0,g,s,undo=True),'distance_internal_gcg':summarize(gd0,gd,1.,undo=False)},sort_keys=True),flush=True)
if __name__=='__main__': main()

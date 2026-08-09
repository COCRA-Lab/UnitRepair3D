"""Quantify context-subset gauge drift induced by first-camera + endpoint-baseline canonicalization.

The transform matches F4Splat's default data logic: divide all camera translations
by the distance between first/last context camera centers, then left-multiply by
the inverse of the first context C2W. No network or images are needed.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; DS=ROOT/'third_party/depthsplat'

def poses_to_c2w(p):
    b=p.shape[0]; w2c=torch.eye(4,dtype=torch.float64).repeat(b,1,1); w2c[:,:3]=p[:,6:].double().reshape(b,3,4); return torch.linalg.inv(w2c)
def angle_deg(R):
    x=((torch.trace(R)-1)/2).clamp(-1,1); return float(torch.acos(x)*180/math.pi)
def f4_gauge(c2w,start,end):
    C=c2w[:,:3,3]; s=torch.linalg.norm(C[end]-C[start]); R0=c2w[start,:3,:3]; C0=C[start]
    canon_centers=(R0.T@(C-C0).T).T/s
    return float(s),R0,canon_centers
def stats(x):
    t=torch.tensor(x,dtype=torch.float64); return {'mean':float(t.mean()),'median':float(t.median()),'max':float(t.max()),'min':float(t.min())}
def run(scene_index=0,window=50,step=5,n_windows=20):
    root=DS/'datasets/dl3dv_960p_test_subset/test'; idx=json.load(open(root/'index.json')); scene=list(idx)[scene_index]; ex=torch.load(root/idx[scene],map_location='cpu')[0]; c2w=poses_to_c2w(ex['cameras'])
    starts=list(range(0,min(step*n_windows,len(c2w)-window+1),step)); gs=[f4_gauge(c2w,s,s+window-1) for s in starts]
    scales=[g[0] for g in gs]; ratios=[]; rotj=[]; overlap_rel=[]
    for i in range(1,len(gs)):
        ratios.append(max(scales[i]/scales[i-1],scales[i-1]/scales[i]))
        rotj.append(angle_deg(gs[i-1][1].T@gs[i][1]))
        a=max(starts[i-1],starts[i]); b=min(starts[i-1]+window-1,starts[i]+window-1); inds=torch.arange(a,b+1)
        x0=gs[i-1][2][inds]; x1=gs[i][2][inds]; denom=torch.sqrt(x0.square().sum(-1).mean()).clamp_min(1e-12); overlap_rel.append(float(torch.sqrt((x1-x0).square().sum(-1).mean())/denom))
    rms=[]; medpair=[]
    C=c2w[:,:3,3]
    for s in starts:
        X=C[s:s+window]; mu=X.mean(0); rms.append(float(torch.sqrt(((X-mu)**2).sum(-1).mean())))
        medpair.append(float(torch.pdist(X).median()))
    return {'scene':scene,'frames':len(c2w),'window':window,'step':step,'num_windows':len(starts),
      'f4_endpoint_baseline':stats(scales),'adjacent_scale_jump_factor':stats(ratios),'adjacent_first_camera_rotation_jump_deg':stats(rotj),
      'overlap_same_camera_canonical_center_relative_rms_mismatch':stats(overlap_rel),'centroid_rms_extent':stats(rms),'median_pairwise_extent':stats(medpair),
      'f4_endpoint_scale_cv':float(torch.tensor(scales).std()/torch.tensor(scales).mean()),'centroid_rms_cv':float(torch.tensor(rms).std()/torch.tensor(rms).mean()),'median_pairwise_cv':float(torch.tensor(medpair).std()/torch.tensor(medpair).mean())}
if __name__=='__main__':
    for i in [0,1]: print(json.dumps(run(i),sort_keys=True))

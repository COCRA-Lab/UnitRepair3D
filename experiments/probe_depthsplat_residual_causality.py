from __future__ import annotations
import json, torch
import torch.nn as nn
import torch.nn.functional as F
import run_depthsplat_gcg as H

class ZeroResidual(nn.Module):
    def forward(self, mono_intermediate_features, cnn_features=None, mv_features=None, depth=None, **kwargs):
        return F.interpolate(depth, scale_factor=4, mode="bilinear", align_corners=True) * 0.0

def rel2(a,b):
    return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))

def main():
    dev=torch.device("cuda:0"); scene,c=H.load_context(0,2); enc=H.make_encoder(dev)
    enc.depth_predictor.upsampler=ZeroResidual().to(dev)
    def run(x):
        with torch.inference_mode():
            return enc(H.todev(x,dev),global_step=0,deterministic=True,scene_names=[scene])
    ref=run(c)
    for s in [0.8,1.25,0.3,3.0]:
        out=run(H.transform(c,s))
        d0=ref["depths"]; d1=out["depths"]/s; sm=H.summarize(ref,out,s,(0,0,0))
        print(json.dumps({"scale":s,"zero_residual_depth_rel_l2_after_undo":rel2(d1,d0),
                          "full_output_means_rel_l2_after_undo":sm["means_rel_l2_after_undo"],
                          "full_output_cov_rel_l2_after_undo":sm["cov_rel_l2_after_undo"]}),flush=True)
if __name__=="__main__": main()

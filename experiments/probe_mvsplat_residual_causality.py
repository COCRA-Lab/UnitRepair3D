from __future__ import annotations
import json, torch
import run_mvsplat_gcg as H

def rel2(a,b): return float(torch.sqrt((a-b).square().mean())/torch.sqrt(b.square().mean()).clamp_min(1e-12))
def main():
    dev=torch.device('cuda:0'); scene,c=H.load_context(0,2); enc=H.make_encoder(dev,2); enc.depth_predictor.wo_depth_refine=True
    def run(x):
        dump={}
        with torch.inference_mode(): g=enc(H.todev(x,dev),global_step=300000,deterministic=True,visualization_dump=dump,scene_names=[scene])
        return g,dump['depth']
    g0,d0=run(c)
    for s in [0.8,1.25,0.3,3.0]:
        g,d=run(H.transform(c,s)); print(json.dumps({'scale':s,'coarse_depth_rel_l2_after_undo':rel2(d/s,d0),'means_rel_l2_after_undo':rel2(g.means/s,g0.means),'cov_rel_l2_after_undo':rel2(g.covariances/(s*s),g0.covariances)},sort_keys=True),flush=True)
if __name__=='__main__': main()

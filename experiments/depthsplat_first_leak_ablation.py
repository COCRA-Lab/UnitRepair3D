#!/usr/bin/env python3
"""Causal first-leak ablation for DepthSplat length-unit equivariance.

This experiment never edits third_party sources.  It composes runtime wrappers/hooks
around four dimensional interfaces and asks which smallest intervention restores the
expected L^k transformation law and final Unit-GCG under passive world-unit changes.

Modes are cumulative by design:
  raw                 no intervention
  warp                dimension the projective-warp Z epsilon only
  upsampler           dimension the learned inverse-depth residual interface only
  upsampler_regressor additionally express metric depth in checkpoint units before
                      the learned Gaussian regressor
  no_warp_full        additionally scale Gaussian covariance back to current units
  full                all of the above plus the projective-warp epsilon

The native gauge has a=1 for every intervention, so all wrappers are algebraic identity
at the released checkpoint convention.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from run_depthsplat_gcg import load_context, make_encoder, summarize, todev, transform  # noqa: E402
from src.unit_trace import expected_exponent_gap, fit_length_exponent  # noqa: E402
import depthsplat_dimensional_render_all as D  # noqa: E402

REF_INV_SPAN = 1.0 / 0.5 - 1.0 / 200.0
EXPECTED = {
    "match0": 0,
    "match1": 0,
    "low_inv": -1,
    "residual_inv": -1,
    "metric_depth": 1,
    "gaussian_means": 1,
    "gaussian_cov": 2,
    "opacity": 0,
    "harmonics": 0,
}
MODE_COMPONENTS = {
    "raw": set(),
    "warp": {"warp"},
    "upsampler": {"upsampler"},
    "upsampler_regressor": {"upsampler", "regressor"},
    "no_warp_full": {"upsampler", "regressor", "gaussian"},
    "full": {"warp", "upsampler", "regressor", "gaussian"},
}


def sample_tensor(x: torch.Tensor, max_elements: int = 100_000) -> torch.Tensor:
    y = x.detach().float().reshape(-1).cpu()
    if y.numel() <= max_elements:
        return y
    idx = torch.linspace(0, y.numel() - 1, max_elements, dtype=torch.float64).long()
    return y[idx]


def set_state(state: D.GaugeState, context: dict) -> float:
    inv_span = float((context["near"].reciprocal() - context["far"].reciprocal()).mean())
    state.a = inv_span / REF_INV_SPAN
    return state.a


class DimensionalUpsampler(nn.Module):
    def __init__(self, base: nn.Module, state: D.GaugeState):
        super().__init__(); self.base = base; self.state = state
    def forward(self, mono_intermediate_features, cnn_features=None, mv_features=None, depth=None, **kwargs):
        if depth is None: raise RuntimeError("expected inverse-depth input")
        a = self.state.a
        residual_ref = self.base(
            mono_intermediate_features,
            cnn_features=cnn_features,
            mv_features=mv_features,
            depth=depth / a,
            **kwargs,
        )
        return residual_ref * a


class DimensionalGaussianAdapter(nn.Module):
    def __init__(self, base: nn.Module, state: D.GaugeState):
        super().__init__(); self.base = base; self.state = state; self.d_in = base.d_in
    def forward(self, *args, **kwargs):
        g = self.base(*args, **kwargs); a = self.state.a
        values = {
            "means": g.means,
            "covariances": g.covariances / (a * a),
            "harmonics": g.harmonics,
            "opacities": g.opacities,
        }
        if hasattr(g, "scales"): values["scales"] = g.scales / a
        if hasattr(g, "rotations"): values["rotations"] = g.rotations
        return type(g)(**values)


def install_subset(model, state: D.GaugeState, components: set[str]):
    cleanups = []
    if "upsampler" in components:
        old = model.depth_predictor.upsampler
        model.depth_predictor.upsampler = DimensionalUpsampler(old, state).to(next(model.parameters()).device)
        cleanups.append(lambda old=old: setattr(model.depth_predictor, "upsampler", old))
    if "regressor" in components:
        def pre(_module, inputs):
            (x,) = inputs; y = x.clone(); y[:, 3:4] *= state.a; return (y,)
        h = model.gaussian_regressor.register_forward_pre_hook(pre)
        cleanups.append(h.remove)
    if "gaussian" in components:
        old = model.gaussian_adapter
        model.gaussian_adapter = DimensionalGaussianAdapter(old, state).to(next(model.parameters()).device)
        cleanups.append(lambda old=old: setattr(model, "gaussian_adapter", old))
    if "warp" in components:
        import src.model.encoder.unimatch.mv_unimatch as mv_unimatch
        old = mv_unimatch.warp_with_pose_depth_candidates
        def warp(feature1, intrinsics, pose, depth, clamp_min_depth=1e-3, grid_sample_disable_cudnn=False):
            return old(feature1, intrinsics, pose, depth,
                       clamp_min_depth=clamp_min_depth / state.a,
                       grid_sample_disable_cudnn=grid_sample_disable_cudnn)
        mv_unimatch.warp_with_pose_depth_candidates = warp
        cleanups.append(lambda old=old: setattr(mv_unimatch, "warp_with_pose_depth_candidates", old))
    def cleanup():
        for fn in reversed(cleanups): fn()
    return cleanup


def capture(model, context: dict, scene: str, device: torch.device, state: D.GaugeState):
    captured = {}
    def up_hook(module, args, kwargs, output):
        captured["low_inv"] = sample_tensor(kwargs["depth"])
        captured["residual_inv"] = sample_tensor(output)
    def pred_hook(module, args, kwargs, output):
        captured["match0"] = sample_tensor(output["match_probs"][0])
        captured["match1"] = sample_tensor(output["match_probs"][1])
    h1 = model.depth_predictor.upsampler.register_forward_hook(up_hook, with_kwargs=True)
    h2 = model.depth_predictor.register_forward_hook(pred_hook, with_kwargs=True)
    try:
        set_state(state, context)
        with torch.inference_mode():
            out = model(todev(context, device), global_step=0, deterministic=True, scene_names=[scene])
    finally:
        h1.remove(); h2.remove()
    g = out["gaussians"]
    captured.update({
        "metric_depth": sample_tensor(out["depths"]),
        "gaussian_means": sample_tensor(g.means),
        "gaussian_cov": sample_tensor(g.covariances),
        "opacity": sample_tensor(g.opacities),
        "harmonics": sample_tensor(g.harmonics),
    })
    return captured, out, float(state.a)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--scene-index",type=int,default=0)
    ap.add_argument("--views",type=int,default=2,choices=[2,4,6])
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--mode",choices=list(MODE_COMPONENTS),required=True)
    ap.add_argument("--scales",type=float,nargs="+",default=[0.5,2.0])
    args=ap.parse_args()
    torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    device=torch.device(args.device); torch.cuda.set_device(device)
    scene, context=load_context(args.scene_index,args.views)
    model=make_encoder(device); state=D.GaugeState()
    cleanup=install_subset(model,state,MODE_COMPONENTS[args.mode])
    try:
        ref_cap, ref_out, a0=capture(model,context,scene,device,state)
        obs={k:[] for k in ref_cap}; final={}; ratios={}
        for s in args.scales:
            cap,out,a=capture(model,transform(context,s),scene,device,state)
            ratios[str(s)]=a
            for k in obs: obs[k].append((float(s),cap[k]))
            final[str(s)]=summarize(ref_out,out,float(s),(0.,0.,0.))
        nodes=[]
        for k,sem in EXPECTED.items():
            fit=fit_length_exponent(ref_cap[k],obs[k])
            nodes.append({
                "node":k,"semantic_exponent":sem,"best_fit_exponent":fit.exponent,
                "best_fit_gap":fit.aggregate_gap,
                "semantic_gap":expected_exponent_gap(ref_cap[k],obs[k],sem),
                "runner_up_exponent":fit.runner_up_exponent,"runner_up_gap":fit.runner_up_gap,
            })
        result={"model":"DepthSplat","mode":args.mode,"components":sorted(MODE_COMPONENTS[args.mode]),
                "scene":scene,"scene_index":args.scene_index,"views":args.views,"scales":args.scales,
                "unit_ratio_reference":a0,"unit_ratios":ratios,"nodes":nodes,"final_geometry":final}
        outdir=ROOT/'results'/'first_leak_ablation';outdir.mkdir(parents=True,exist_ok=True)
        outpath=outdir/f'depthsplat_{args.mode}_scene{args.scene_index}_{args.views}v.json'
        outpath.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,sort_keys=True)); print('RESULT_JSON='+str(outpath))
    finally:
        cleanup()

if __name__=='__main__': main()

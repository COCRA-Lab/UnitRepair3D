"""Second-pass MVSplat dimensional audit.

Fixes an error in the first probe: ``to_disparity`` emits both delta disparity
(L^-1) and raw density logits (L^0), so only the disparity channels may be
rescaled. The script also records the native translation GCG floor and internal
refinement drift to distinguish dimensional leakage from ordinary FP32/projective
numerical sensitivity.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run_mvsplat_gcg as H  # noqa: E402

REF_INV_SPAN = 1.0 / 0.5 - 1.0 / 200.0


def rel2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.sqrt((a - b).square().mean())
        / torch.sqrt(b.square().mean()).clamp_min(1e-12)
    )


class State:
    a: float = 1.0
    captures: dict[str, torch.Tensor]

    def __init__(self):
        self.captures = {}


def install(enc, state: State, normalize_warp_units: bool = False):
    handles = []
    gpp = enc.cfg.gaussians_per_pixel
    disparity_channel = 3 + enc.cfg.depth_unet_feat_dim

    def refine_pre(_module, inputs):
        (x,) = inputs
        state.captures["refine_input_before_unit_fix"] = x.detach().clone()
        y = x.clone()
        y[:, disparity_channel : disparity_channel + 1] /= state.a
        state.captures["refine_input_after_unit_fix"] = y.detach().clone()
        return (y,)

    def refine_post(_module, _inputs, output):
        state.captures["refine_out"] = output.detach().clone()
        return output

    def disp_pre_capture(_module, inputs):
        state.captures["to_disparity_input"] = inputs[0].detach().clone()

    def disp_post(_module, _inputs, output):
        state.captures["to_disparity_raw"] = output.detach().clone()
        y = output.clone()
        y[:, :gpp] *= state.a  # delta disparity is L^-1
        # y[:, gpp:] are raw density logits and stay dimensionless.
        state.captures["to_disparity_fixed"] = y.detach().clone()
        return y

    handles.append(enc.depth_predictor.refine_unet.register_forward_pre_hook(refine_pre))
    handles.append(enc.depth_predictor.refine_unet.register_forward_hook(refine_post))
    handles.append(enc.depth_predictor.to_disparity.register_forward_pre_hook(disp_pre_capture))
    handles.append(enc.depth_predictor.to_disparity.register_forward_hook(disp_post))

    warp_restore = None
    if normalize_warp_units:
        import src.model.encoder.costvolume.depth_predictor_multiview as depth_module
        original_warp = depth_module.warp_with_pose_depth_candidates

        def reference_unit_warp(feature1, intrinsics, pose, depth, *args, **kwargs):
            # pose translation and metric depth both have exponent +1. Multiplying
            # both by a (current/reference inverse-length ratio) changes only their
            # numerical unit, not the projected coordinates.
            p = pose.clone()
            p[:, :3, 3] *= state.a
            d = depth * state.a
            return original_warp(feature1, intrinsics, p, d, *args, **kwargs)

        depth_module.warp_with_pose_depth_candidates = reference_unit_warp
        warp_restore = lambda: setattr(depth_module, "warp_with_pose_depth_candidates", original_warp)
    return handles, warp_restore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2, choices=[2, 4, 6])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="*", default=[0.8, 1.25, 0.3, 3.0])
    ap.add_argument("--normalize-warp-units", action="store_true")
    args = ap.parse_args()

    dev = torch.device(args.device)
    scene, context = H.load_context(args.scene_index, args.views)
    enc = H.make_encoder(dev, args.views)
    state = State()
    handles, warp_restore = install(enc, state, args.normalize_warp_units)

    def set_a(x):
        invspan = float((1.0 / x["near"] - 1.0 / x["far"]).mean())
        state.a = invspan / REF_INV_SPAN

    def run(x):
        set_a(x)
        state.captures = {}
        dump = {}
        with torch.inference_mode():
            g = enc(
                H.todev(x, dev),
                global_step=300000,
                deterministic=True,
                visualization_dump=dump,
                scene_names=[scene],
            )
        return g, dump["depth"].detach().clone(), {
            k: v.detach().clone() for k, v in state.captures.items()
        }

    try:
        g0, d0, c0 = run(context)
        print(json.dumps({
            "event": "setup",
            "scene": scene,
            "views": args.views,
            "depth_unet_feat_dim": enc.cfg.depth_unet_feat_dim,
            "disparity_channel": 3 + enc.cfg.depth_unet_feat_dim,
            "native_a": state.a,
            "normalize_warp_units": args.normalize_warp_units,
        }, sort_keys=True), flush=True)

        # Translation should have no dimensional effect. Its residual is a useful
        # empirical numerical floor for this implementation.
        gt, dt, ct = run(H.transform(context, 1.0, (5.0, -3.0, 2.0)))
        t = torch.tensor([5.0, -3.0, 2.0], device=gt.means.device)
        print(json.dumps({
            "event": "translation_floor",
            "depth_rel_l2": rel2(dt, d0),
            "means_rel_l2": rel2(gt.means - t, g0.means),
            "cov_rel_l2": rel2(gt.covariances, g0.covariances),
            "opacity_rel_l2": rel2(gt.opacities, g0.opacities),
            "refine_input_after_rel_l2": rel2(ct["refine_input_after_unit_fix"], c0["refine_input_after_unit_fix"]),
            "refine_out_rel_l2": rel2(ct["refine_out"], c0["refine_out"]),
            "delta_raw_rel_l2": rel2(ct["to_disparity_raw"][:, :1], c0["to_disparity_raw"][:, :1]),
            "density_raw_rel_l2": rel2(ct["to_disparity_raw"][:, 1:], c0["to_disparity_raw"][:, 1:]),
        }, sort_keys=True), flush=True)

        for s in args.scales:
            g, d, c = run(H.transform(context, s))
            item = {
                "event": "scale",
                "scale": s,
                "a": state.a,
                "expected_a": 1.0 / s,
                "depth_rel_l2_after_undo": rel2(d / s, d0),
                "means_rel_l2_after_undo": rel2(g.means / s, g0.means),
                "cov_rel_l2_after_undo": rel2(g.covariances / (s * s), g0.covariances),
                "opacity_rel_l2": rel2(g.opacities, g0.opacities),
                "refine_input_after_rel_l2": rel2(c["refine_input_after_unit_fix"], c0["refine_input_after_unit_fix"]),
                "refine_out_rel_l2": rel2(c["refine_out"], c0["refine_out"]),
                # Raw head output is in checkpoint units after dimensional input normalization.
                "delta_raw_rel_l2": rel2(c["to_disparity_raw"][:, :1], c0["to_disparity_raw"][:, :1]),
                "density_raw_rel_l2": rel2(c["to_disparity_raw"][:, 1:], c0["to_disparity_raw"][:, 1:]),
            }
            print(json.dumps(item, sort_keys=True), flush=True)
    finally:
        for h in handles:
            h.remove()
        if warp_restore is not None:
            warp_restore()


if __name__ == "__main__":
    main()

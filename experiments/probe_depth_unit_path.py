"""Localize scale-gauge failure inside DepthSplat's depth predictor.

The plane-sweep geometry should be scale equivariant when camera translation and
metric depth are scaled together. This probe captures the two match-probability
volumes, the low-resolution inverse-depth estimate entering the DPT upsampler,
and the DPT residual inverse-depth. Under a world scaling s, inverse-depth
quantities should transform as q' = q / s, while dimensionless match
probabilities should remain invariant.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from run_depthsplat_gcg import load_context, make_encoder, todev, transform  # noqa: E402


def rel2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.linalg.vector_norm((a - b).reshape(-1))
        / torch.linalg.vector_norm(b.reshape(-1)).clamp_min(1e-12)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-index", type=int, default=0)
    ap.add_argument("--views", type=int, default=2, choices=[2, 4, 6])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="*", default=[0.8, 1.25, 0.3, 3.0])
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device(args.device)
    scene, context = load_context(args.scene_index, args.views)
    encoder = make_encoder(dev)

    def probe(ctx: dict) -> dict[str, torch.Tensor]:
        captured: dict[str, torch.Tensor] = {}

        def hook(module, positional, kwargs, output):
            captured["low_inv"] = kwargs["depth"].detach().float().cpu()
            captured["residual_inv"] = output.detach().float().cpu()

        handle = encoder.depth_predictor.upsampler.register_forward_hook(hook, with_kwargs=True)
        x = todev(ctx, dev)
        try:
            with torch.inference_mode():
                result = encoder.depth_predictor(
                    x["image"],
                    attn_splits_list=[2],
                    min_depth=1.0 / x["far"],
                    max_depth=1.0 / x["near"],
                    intrinsics=x["intrinsics"],
                    extrinsics=x["extrinsics"],
                    nn_matrix=None,
                )
        finally:
            handle.remove()
        captured["metric_depth"] = result["depth_preds"][-1].detach().float().cpu()
        captured["match0"] = result["match_probs"][0].detach().float().cpu()
        captured["match1"] = result["match_probs"][1].detach().float().cpu()
        return captured

    ref = probe(context)
    print(json.dumps({"event": "setup", "scene": scene, "views": args.views}), flush=True)
    for scale in args.scales:
        got = probe(transform(context, scale))
        row = {
            "event": "result",
            "scene": scene,
            "views": args.views,
            "scale": scale,
            "match0_rel_l2": rel2(got["match0"], ref["match0"]),
            "match1_rel_l2": rel2(got["match1"], ref["match1"]),
            "low_inv_rel_l2_after_expected_rescale": rel2(got["low_inv"] * scale, ref["low_inv"]),
            "residual_inv_rel_l2_after_expected_rescale": rel2(got["residual_inv"] * scale, ref["residual_inv"]),
            "residual_abs_mean_ref": float(ref["residual_inv"].abs().mean()),
            "residual_abs_mean_scaled": float(got["residual_inv"].abs().mean()),
            "metric_depth_rel_l2_after_undo": rel2(got["metric_depth"] / scale, ref["metric_depth"]),
        }
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

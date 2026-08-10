#!/usr/bin/env python3
"""Prospectively locked TokenGS boundary control on the fixed 21 DL3DV scenes.

This is intentionally not reported as a UnitRepair success. The released
TokenGS config uses a constant scene scale. Its repository also provides a
deterministic camera-distance canonicalization. We test three different facts:

1. released constant convention under a passive external length-unit change;
2. distance canonicalization's internal scale GCG;
3. the native output drift caused by switching the released checkpoint from
   constant to distance mode at the original scene.

The preregistration was written before any TokenGS run on these 21 scenes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.depthsplat_prevalence_unit_gcg as P
import experiments.run_tokengs_gcg as T

PREREG = ROOT / "experiments" / "tokengs_21scene_boundary_prereg.json"
OUT_DIR = ROOT / "results" / "tokengs_21scene"


def load_scene(example: dict, scene: str):
    evaluation = json.loads(P.EVAL_INDEX.read_text())
    inds = torch.tensor(evaluation[scene]["context"], dtype=torch.long)
    if inds.numel() != 2:
        raise ValueError(f"expected 2 context views for {scene}")
    imgs = torch.stack([P.decode(example["images"][int(i)]) for i in inds])
    h, w = imgs.shape[-2:]
    poses = example["cameras"][inds]
    fx, fy, cx, cy = poses[:, :4].T
    intrinsics_pixel = torch.stack([fx * w, fy * h, cx * w, cy * h], dim=-1)
    c2w = T.convert_poses(example["cameras"])[inds]
    return inds, imgs, intrinsics_pixel, c2w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    prereg = json.loads(PREREG.read_text())
    manifest = json.loads(P.MANIFEST.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk} not in frozen manifest")
    scales = [float(x) for x in prereg["unit_scales"]]
    thresholds = prereg["thresholds"]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scenes = P.scenes_for_chunk(args.chunk)
    examples = P.load_chunk_examples(args.chunk)
    if set(scenes) != set(examples):
        raise RuntimeError("manifest chunk payload mismatch")

    model = T.make_model(device)
    rows = []
    for scene in scenes:
        inds, imgs, K, c2w = load_scene(examples[scene], scene)

        def run(cams, mode):
            enc, dec, meta = T.prepare(imgs, K, cams, mode)
            enc = T.mv(enc, device)
            dec = T.mv(dec, device)
            with torch.inference_mode():
                latent = model.forward_encoder(enc)
                gaussians = model.forward_decoder(latent, dec)
            return gaussians, meta

        g0, constant_meta = run(c2w, "constant")
        gd0, distance_meta = run(c2w, "distance")
        intervention = T.summarize(g0, gd0, 1.0, undo=False)
        native_material = intervention["rgb_rel_l2"] > float(
            thresholds["native_intervention_material_rgb_rel_l2_gt"]
        )

        scale_rows = {}
        for scale in scales:
            scaled_c2w = c2w.clone()
            scaled_c2w[:, :3, 3] *= float(scale)
            g, _ = run(scaled_c2w, "constant")
            gd, _ = run(scaled_c2w, "distance")
            constant = T.summarize(g0, g, float(scale), undo=True)
            distance = T.summarize(gd0, gd, 1.0, undo=False)
            checks = {
                "constant_raw_failure": constant["rgb_rel_l2"] > float(
                    thresholds["constant_raw_failure_rgb_rel_l2_gt"]
                ),
                "distance_rgb_success": distance["rgb_rel_l2"] < float(
                    thresholds["distance_gcg_success_rgb_rel_l2_lt"]
                ),
                "distance_means_success": distance["means_rel_l2"] < float(
                    thresholds["distance_gcg_success_means_rel_l2_lt"]
                ),
                "distance_scales_success": distance["scales_rel_l2"] < float(
                    thresholds["distance_gcg_success_scales_rel_l2_lt"]
                ),
            }
            scale_rows[str(float(scale))] = {
                "constant_after_external_undo": constant,
                "distance_internal_gcg": distance,
                "checks": checks,
            }
            del g, gd

        row = {
            "scene": scene,
            "chunk": args.chunk,
            "context_indices": [int(x) for x in inds.tolist()],
            "constant_meta": constant_meta,
            "distance_meta": distance_meta,
            "native_distance_intervention": intervention,
            "native_intervention_material": native_material,
            "scales": scale_rows,
        }
        rows.append(row)
        print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
        del g0, gd0
        torch.cuda.empty_cache()

    payload = {
        "metadata": {
            "model": "TokenGS released dl3dv_latent_2v_ssim checkpoint",
            "manifest": str(P.MANIFEST.relative_to(ROOT)),
            "preregistration": str(PREREG.relative_to(ROOT)),
            "chunk": args.chunk,
            "scales": scales,
            "interpretation": "distance mode is a canonicalization control and is never counted as an identity-preserving UnitRepair success",
        },
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"tokengs_boundary_{args.chunk.removesuffix('.torch')}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"RESULT_JSON={out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prospectively frozen TokenGS dual-canonicalizer identifiability test.

The released checkpoint uses mean-camera normalization plus constant scene scale
0.15. The repository also implements distance and bound canonicalizers. This
runner asks whether both alternatives can close the same passive scale orbit
while disagreeing with the released native checkpoint mapping and with each
other. It is a control/identifiability experiment, not a UnitRepair success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.depthsplat_prevalence_unit_gcg as P  # noqa: E402
import experiments.run_tokengs_gcg as T  # noqa: E402
import experiments.tokengs_21scene_boundary as B  # noqa: E402

PROTOCOL = ROOT / "experiments" / "tokengs_dual_canonicalizer_protocol.json"
LOCKED_PROTOCOL_SHA = "858a1970b17a8bba4d312e050ff2b1926537667a8e456f401c26f87d9fe32c1d"
OUT_DIR = ROOT / "results" / "tokengs_dual_canonicalizer"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_mode(imgs, K, c2w, mode: str):
    """Mirror pinned TokenGS Provider mean-cam + scene-scale logic."""
    tf = T.ImageTransform(crop_size=(256, 448), sample_size=(256, 448), max_crop=True)
    imgs, shift, scale, _ = tf.preprocess_images(imgs)
    K = torch.stack(
        [
            K[:, 0] * scale[0],
            K[:, 1] * scale[1],
            (K[:, 2] + shift[0]) * scale[0],
            (K[:, 3] + shift[1]) * scale[1],
        ],
        dim=-1,
    )
    c2w = T.mean_cam_normalize(c2w)
    if mode == "constant":
        factor = 0.15
    elif mode == "distance":
        dist = torch.norm(c2w[:, :3, 3] - c2w[0:1, :3, 3], dim=1).max().clamp_min(1e-6)
        factor = float(0.15 / dist)
    elif mode == "bound":
        position_max = c2w[:, :3, 3].abs().max().clamp_min(1e-6)
        factor = float(0.15 / position_max)
    else:
        raise ValueError(mode)
    c2w = c2w.clone()
    c2w[:, :3, 3] *= factor
    plucker, ro, rd = T.ray_condition(K[None], c2w[None], 256, 448, device=K.device)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    norm = (imgs - mean) / std
    enc = T.ModelInputEncoder(
        images_rgb=norm[None],
        plucker=plucker[None],
        rays_os=ro[None],
        rays_ds=rd[None],
        intrinsics_input=K[None],
        cam_to_world_input=c2w[None],
        images_rgb_unnormalized=imgs[None],
    )
    dec = T.ModelInputDecoder(time_embedding_target=None, cam_view=None, intrinsics=None)
    return enc, dec, {
        "factor": factor,
        "camera_rms": float(
            torch.sqrt((c2w[:, :3, 3] - c2w[:, :3, 3].mean(0)).square().sum(-1).mean())
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if sha256(PROTOCOL) != LOCKED_PROTOCOL_SHA:
        raise RuntimeError("TokenGS dual-canonicalizer protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    if sha256(ROOT / "third_party/tokengs/tokengs/options.py") != pre["source_provenance"]["options_sha256"]:
        raise RuntimeError("TokenGS options source changed after freeze")
    if sha256(ROOT / "third_party/tokengs/tokengs/data/provider.py") != pre["source_provenance"]["provider_sha256"]:
        raise RuntimeError("TokenGS provider source changed after freeze")
    if sha256(ROOT / "experiments/run_tokengs_gcg.py") != pre["source_provenance"]["existing_runner_sha256"]:
        raise RuntimeError("TokenGS reference runner changed after freeze")
    if sha256(ROOT / "experiments/tokengs_21scene_boundary_prereg.json") != pre["source_provenance"]["prior_boundary_prereg_sha256"]:
        raise RuntimeError("prior TokenGS preregistration changed")

    manifest = json.loads(P.MANIFEST.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk} not in frozen manifest")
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
    scales = [float(x) for x in pre["unit_scales"]]
    th = pre["thresholds"]
    rows = []

    def infer(imgs, K, cams, mode):
        enc, dec, meta = prepare_mode(imgs, K, cams, mode)
        enc = T.mv(enc, device)
        dec = T.mv(dec, device)
        with torch.inference_mode():
            latent = model.forward_encoder(enc)
            gaussians = model.forward_decoder(latent, dec)
        return gaussians, meta

    for scene in scenes:
        inds, imgs, K, c2w = B.load_scene(examples[scene], scene)
        g_const, meta_const = infer(imgs, K, c2w, "constant")
        g_dist, meta_dist = infer(imgs, K, c2w, "distance")
        g_bound, meta_bound = infer(imgs, K, c2w, "bound")

        native = {
            "constant_vs_distance": T.summarize(g_const, g_dist, 1.0, undo=False),
            "constant_vs_bound": T.summarize(g_const, g_bound, 1.0, undo=False),
            "distance_vs_bound": T.summarize(g_dist, g_bound, 1.0, undo=False),
        }
        native_checks = {
            name + "_material": row["rgb_rel_l2"] > float(th["native_material_rgb_rel_l2_gt"])
            for name, row in native.items()
        }

        scale_rows = {}
        for s in scales:
            scaled = c2w.clone()
            scaled[:, :3, 3] *= s
            gd, _ = infer(imgs, K, scaled, "distance")
            gb, _ = infer(imgs, K, scaled, "bound")
            distance = T.summarize(g_dist, gd, 1.0, undo=False)
            bound = T.summarize(g_bound, gb, 1.0, undo=False)
            checks = {
                "distance_rgb": distance["rgb_rel_l2"] < float(th["canonicalizer_rgb_rel_l2_lt"]),
                "distance_means": distance["means_rel_l2"] < float(th["canonicalizer_means_rel_l2_lt"]),
                "distance_scales": distance["scales_rel_l2"] < float(th["canonicalizer_scales_rel_l2_lt"]),
                "bound_rgb": bound["rgb_rel_l2"] < float(th["canonicalizer_rgb_rel_l2_lt"]),
                "bound_means": bound["means_rel_l2"] < float(th["canonicalizer_means_rel_l2_lt"]),
                "bound_scales": bound["scales_rel_l2"] < float(th["canonicalizer_scales_rel_l2_lt"]),
            }
            scale_rows[str(s)] = {
                "distance_internal_gcg": distance,
                "bound_internal_gcg": bound,
                "checks": checks,
            }
            del gd, gb

        row = {
            "scene": scene,
            "chunk": args.chunk,
            "context_indices": [int(x) for x in inds.tolist()],
            "meta": {"constant": meta_const, "distance": meta_dist, "bound": meta_bound},
            "native_pairwise": native,
            "native_checks": native_checks,
            "scales": scale_rows,
        }
        rows.append(row)
        print(
            json.dumps(
                {
                    "event": "scene_done",
                    "scene": scene,
                    "chunk": args.chunk,
                    "factors": {k: v["factor"] for k, v in row["meta"].items()},
                    "native_rgb": {k: v["rgb_rel_l2"] for k, v in native.items()},
                    "native_checks": native_checks,
                    "all_scale_checks": all(all(z["checks"].values()) for z in scale_rows.values()),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        del g_const, g_dist, g_bound
        torch.cuda.empty_cache()

    payload = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "protocol_sha256": LOCKED_PROTOCOL_SHA,
            "model": pre["model"],
            "chunk": args.chunk,
            "scales": scales,
            "claim_boundary": pre["claim_boundary"],
        },
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"tokengs_dual_{args.chunk.removesuffix('.torch')}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"RESULT_JSON={out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prevalence-scale Unit-GCG probe on a preregistered 21-scene DL3DV subset.

This experiment is intentionally encoder/geometry-only.  It answers the P0
question "is the unit leak prevalent beyond the original two demonstration
scenes?" before spending substantially more compute on all-target rendering.

The selected chunks are fixed in ``dl3dv_prevalence_manifest.json`` before any
of these scenes are evaluated.  Raw and dimensional modes are run in separate
processes so the dimensional wrapper's projective-warp monkey patch cannot
contaminate the raw baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.run_depthsplat_gcg as H
import experiments.depthsplat_dimensional_render_all as D
from src.reconstruction_contracts import full_depthsplat_plan
from src.unit_repair import install_repair

DATA = ROOT / "external_data" / "depthsplat" / "dl3dv_480p_test_large" / "test"
DS = ROOT / "third_party" / "depthsplat"
MANIFEST = ROOT / "experiments" / "dl3dv_prevalence_manifest.json"
EVAL_INDEX = DS / "assets" / "dl3dv_start_0_distance_50_ctx_2v_video_0_50.json"
IMAGE_SHAPE = (256, 448)
REFERENCE_NEAR = 0.5
REFERENCE_FAR = 200.0


def decode(raw: torch.Tensor) -> torch.Tensor:
    return pil_to_tensor(Image.open(BytesIO(raw.numpy().tobytes())).convert("RGB")).float() / 255.0


def load_chunk_examples(chunk_name: str) -> dict[str, dict]:
    path = DATA / chunk_name
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, (list, tuple)):
        raise TypeError(f"unexpected chunk payload type: {type(payload)!r}")
    out = {}
    for example in payload:
        key = example.get("key")
        if not isinstance(key, str):
            raise ValueError(f"chunk {chunk_name} contains example without string key")
        out[key] = example
    return out


def scenes_for_chunk(chunk_name: str) -> list[str]:
    index = json.loads((DATA / "index.json").read_text())
    scenes = [scene for scene, fn in index.items() if fn == chunk_name]
    if len(scenes) != 3:
        raise ValueError(f"expected preregistered 3-scene chunk, got {len(scenes)} for {chunk_name}")
    return scenes


def make_context(example: dict, scene: str) -> dict:
    evaluation = json.loads(EVAL_INDEX.read_text())
    if scene not in evaluation:
        raise KeyError(f"scene {scene} missing from official evaluation index")
    inds = torch.tensor(evaluation[scene]["context"], dtype=torch.long)
    if inds.numel() != 2:
        raise ValueError(f"expected 2 context views for {scene}, got {inds.tolist()}")

    c2w, intrinsics = H.convert_poses(example["cameras"])
    images = torch.stack([decode(example["images"][int(i)]) for i in inds])
    images, intrinsics = H.rescale_and_crop(images, intrinsics[inds], IMAGE_SHAPE, depths=None)
    context = {
        "image": images[None],
        "intrinsics": intrinsics[None],
        "extrinsics": c2w[inds][None],
        "near": torch.full((1, len(inds)), REFERENCE_NEAR, dtype=torch.float32),
        "far": torch.full((1, len(inds)), REFERENCE_FAR, dtype=torch.float32),
        "index": inds[None],
    }
    return context


def run_mode(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    manifest = json.loads(MANIFEST.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk} is not in preregistered manifest")

    scenes = scenes_for_chunk(args.chunk)
    examples = load_chunk_examples(args.chunk)
    if set(scenes) != set(examples):
        raise ValueError(
            f"index/chunk mismatch for {args.chunk}: index={sorted(scenes)}, payload={sorted(examples)}"
        )

    model = H.make_encoder(device)
    state = D.GaugeState()
    if args.mode == "dimensional":
        cleanup = D.install_dimensional_adapter(model, state)
    elif args.mode == "compiled":
        installed = install_repair(model, full_depthsplat_plan(model), lambda: state.a)
        cleanup = installed.close
    else:
        cleanup = None
    rows = []
    try:
        for scene in scenes:
            context_cpu = make_context(examples[scene], scene)
            context = H.todev(context_cpu, device)

            if args.mode in ("dimensional", "compiled"):
                D.set_unit_state(state, context)
            else:
                state.a = 1.0
            with torch.inference_mode():
                reference = model(context, global_step=0, deterministic=True, scene_names=[scene])

            camera_centers = context_cpu["extrinsics"][0, :, :3, 3]
            row = {
                "scene": scene,
                "chunk": args.chunk,
                "mode": args.mode,
                "views": 2,
                "context_indices": context_cpu["index"].tolist(),
                "camera_rms": float(camera_centers.square().sum(-1).mean().sqrt()),
                "scales": {},
            }

            for scale in args.scales:
                scaled = H.transform(context_cpu, scale)
                scaled_dev = H.todev(scaled, device)
                if args.mode in ("dimensional", "compiled"):
                    D.set_unit_state(state, scaled_dev)
                else:
                    state.a = 1.0
                with torch.inference_mode():
                    prediction = model(
                        scaled_dev,
                        global_step=0,
                        deterministic=True,
                        scene_names=[scene],
                    )
                metrics = H.summarize(reference, prediction, scale, (0.0, 0.0, 0.0))
                metrics["unit_ratio_a"] = state.a
                metrics["expected_a"] = 1.0 / float(scale) if args.mode in ("dimensional", "compiled") else 1.0
                row["scales"][str(float(scale))] = metrics
                del prediction, scaled_dev

            rows.append(row)
            print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
            del reference, context
            torch.cuda.empty_cache()
    finally:
        if cleanup is not None:
            cleanup()

    out = {
        "metadata": {
            "dataset": "haofeixu/dl3dv-480p-chunks:test",
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "chunk": args.chunk,
            "mode": args.mode,
            "scales": args.scales,
            "reference_near": REFERENCE_NEAR,
            "reference_far": REFERENCE_FAR,
        },
        "rows": rows,
    }
    out_dir = ROOT / "results" / "prevalence"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"depthsplat_{args.mode}_{args.chunk.removesuffix('.torch')}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RESULT_JSON={out_path}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", required=True)
    p.add_argument("--mode", choices=["raw", "dimensional", "compiled"], required=True)
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    run_mode(parse_args())

#!/usr/bin/env python3
"""21-scene confirmatory test of the learned inverse-depth residual as first catastrophic unit leak.

Protocol is locked in dl3dv_upsampler_only_confirmation_protocol.json before any
21-scene result is generated. This is a mechanism-derived confirmation, not the
original prevalence preregistration. Third-party source is never edited.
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

import experiments.run_depthsplat_gcg as H
import experiments.depthsplat_dimensional_render_all as D
import experiments.depthsplat_prevalence_unit_gcg as P
from experiments.depthsplat_first_leak_ablation import install_subset

PROTOCOL = ROOT / "experiments" / "dl3dv_upsampler_only_confirmation_protocol.json"


def run(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    protocol = json.loads(PROTOCOL.read_text())
    manifest = json.loads(P.MANIFEST.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk} is not in fixed manifest")

    scenes = P.scenes_for_chunk(args.chunk)
    examples = P.load_chunk_examples(args.chunk)
    if set(scenes) != set(examples):
        raise ValueError("index/chunk mismatch")

    model = H.make_encoder(device)
    state = D.GaugeState()
    cleanup = install_subset(model, state, {"upsampler"})
    rows = []
    try:
        for scene in scenes:
            context_cpu = P.make_context(examples[scene], scene)
            context = H.todev(context_cpu, device)
            D.set_unit_state(state, context)
            with torch.inference_mode():
                reference = model(context, global_step=0, deterministic=True, scene_names=[scene])

            row = {"scene": scene, "chunk": args.chunk, "mode": "upsampler_only", "views": 2, "scales": {}}
            for scale in args.scales:
                scaled = H.transform(context_cpu, scale)
                scaled_dev = H.todev(scaled, device)
                D.set_unit_state(state, scaled_dev)
                with torch.inference_mode():
                    prediction = model(scaled_dev, global_step=0, deterministic=True, scene_names=[scene])
                metrics = H.summarize(reference, prediction, scale, (0.0, 0.0, 0.0))
                metrics["unit_ratio_a"] = float(state.a)
                row["scales"][str(float(scale))] = metrics
                del prediction, scaled_dev
            rows.append(row)
            print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
            del reference, context
            torch.cuda.empty_cache()
    finally:
        cleanup()

    out = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)),
            "manifest": str(P.MANIFEST.relative_to(ROOT)),
            "chunk": args.chunk,
            "mode": "upsampler_only",
            "scales": args.scales,
            "protocol_sha256": "78340a7edc2828979e5c056f748130767a47a8c5fc8f65594ddbf639a4877510"
        },
        "rows": rows,
    }
    out_dir = ROOT / "results" / "upsampler_only_prevalence"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"depthsplat_upsampler_only_{args.chunk.removesuffix('.torch')}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RESULT_JSON={out_path}", flush=True)
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", required=True)
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

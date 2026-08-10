#!/usr/bin/env python3
"""Run released RE10K-trained checkpoints on the frozen 21-scene DL3DV unit protocol.

This experiment reuses the already validated fixed-21 RGB runners while changing
only checkpoint-native dataset conventions (image size and near/far) and the
released checkpoint weights.  It is an OOD metamorphic correctness test, not a
standard DL3DV image-quality benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PREREG = ROOT / "experiments" / "re10k_checkpoint_dl3dv_21scene_prereg.json"
NAMESPACE = "re10k_checkpoint_dl3dv_21scene"


def run_depthsplat(args, prereg):
    import experiments.depthsplat_prevalence_rgb_gcg as R
    import experiments.depthsplat_prevalence_unit_gcg as P
    import experiments.depthsplat_dimensional_render_all as D
    import experiments.depthsplat_re10k_unit_gcg as RE
    import experiments.run_depthsplat_gcg as H

    spec = prereg["models"]["DepthSplat-RE10K"]
    P.IMAGE_SHAPE = tuple(spec["image_shape"])
    P.REFERENCE_NEAR = float(spec["near"])
    P.REFERENCE_FAR = float(spec["far"])
    D.REF_INV_SPAN = 1.0 / P.REFERENCE_NEAR - 1.0 / P.REFERENCE_FAR

    original_make_encoder = H.make_encoder
    H.make_encoder = lambda device: RE.make_encoder().eval().to(device)
    try:
        result = R.run_mode(SimpleNamespace(
            chunk=args.chunk,
            mode=args.mode,
            device=args.device,
            scales=[float(x) for x in prereg["unit_scales"]],
            output_namespace=NAMESPACE,
        ))
    finally:
        H.make_encoder = original_make_encoder

    result["metadata"].update({
        "cross_checkpoint_preregistration": str(PREREG.relative_to(ROOT)),
        "model": "DepthSplat released RE10K base checkpoint",
        "checkpoint": spec["checkpoint"],
        "checkpoint_sha256": hashlib.sha256((ROOT / spec["checkpoint"]).read_bytes()).hexdigest(),
        "checkpoint_native_image_shape": spec["image_shape"],
        "checkpoint_native_near": spec["near"],
        "checkpoint_native_far": spec["far"],
        "protocol_role": "OOD passive-unit metamorphic correctness; not standard DL3DV quality",
    })
    out = ROOT / "results" / NAMESPACE / "depthsplat" / f"depthsplat_{args.mode}_{args.chunk.removesuffix('.torch')}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    return out


def run_mvsplat(args, prereg):
    import experiments.mvsplat_21scene_unit_gcg as R
    import experiments.mvsplat_dimensional_render_all as MR
    import experiments.run_mvsplat_gcg as H

    spec = prereg["models"]["MVSplat-RE10K"]
    R.IMAGE_SHAPE = tuple(spec["image_shape"])
    R.NEAR = float(spec["near"])
    R.FAR = float(spec["far"])
    MR.REF_INV_SPAN = 1.0 / R.NEAR - 1.0 / R.FAR

    checkpoint = ROOT / spec["checkpoint"]
    original_make_encoder = H.make_encoder

    def make_re10k_encoder(device, views):
        encoder = original_make_encoder(device, views)
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        state = {k[len("encoder.") :]: v for k, v in raw.items() if k.startswith("encoder.")}
        loaded = encoder.load_state_dict(state, strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise RuntimeError((loaded.missing_keys, loaded.unexpected_keys))
        return encoder

    H.make_encoder = make_re10k_encoder
    try:
        result = R.run(SimpleNamespace(
            chunk=args.chunk,
            mode=args.mode,
            device=args.device,
            scales=[float(x) for x in prereg["unit_scales"]],
            output_namespace=NAMESPACE,
        ))
    finally:
        H.make_encoder = original_make_encoder

    result["metadata"].update({
        "cross_checkpoint_preregistration": str(PREREG.relative_to(ROOT)),
        "model": "MVSplat released RE10K checkpoint",
        "checkpoint": spec["checkpoint"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_native_image_shape": spec["image_shape"],
        "checkpoint_native_near": spec["near"],
        "checkpoint_native_far": spec["far"],
        "protocol_role": "OOD passive-unit metamorphic correctness; not standard DL3DV quality",
    })
    out = ROOT / "results" / NAMESPACE / "mvsplat" / f"mvsplat_{args.mode}_{args.chunk.removesuffix('.torch')}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat"], required=True)
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--mode", choices=["raw", "compiled"], required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    prereg = json.loads(PREREG.read_text())
    allowed = {x["file"] for x in json.loads((ROOT / prereg["source_manifest"]).read_text())["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"chunk {args.chunk!r} is outside the frozen manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    out = run_depthsplat(args, prereg) if args.model == "depthsplat" else run_mvsplat(args, prereg)
    print(f"CROSS_CHECKPOINT_RESULT={out}", flush=True)


if __name__ == "__main__":
    main()

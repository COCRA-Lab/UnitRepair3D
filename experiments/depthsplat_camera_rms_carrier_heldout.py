#!/usr/bin/env python3
"""Held-out camera-RMS carrier control for DepthSplat.

Protocol is fixed by unit_carrier_ablation_prereg.json.  A single global q0 is
calibrated on the three scenes in 000021 and frozen.  This script evaluates the
remaining 18 scenes.  It asks two distinct questions:

1. Does camera-RMS canonicalization preserve the released checkpoint's native
   function?  Compare to an independently loaded raw model at the native gauge.
2. Is the resulting *modified* function nevertheless equivariant to passive
   scale changes?  Compare its own native prediction to scaled predictions.

No third-party source or checkpoint is modified.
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
import experiments.depthsplat_prevalence_rgb_gcg as R
import experiments.depthsplat_dimensional_render_all as D
import experiments.run_depthsplat_gcg as H
import experiments.depthsplat_quality as Q
from src.unit_gauge import camera_rms_length_unit

PREREG = ROOT / "experiments" / "unit_carrier_ablation_prereg.json"
CALIB = ROOT / "results" / "unit_carrier_camera_rms_calibration.json"
OUT = ROOT / "results" / "carrier_ablation"


def set_camera_rms_state(state: D.GaugeState, context: dict, q0: float) -> tuple[float, float]:
    q = float(camera_rms_length_unit(context["extrinsics"]).mean().item())
    # D.GaugeState.a is current/reference inverse-length ratio.  Camera RMS is
    # an L^1 carrier, so a = 1/u = q0/q and therefore a' = a/s.
    state.a = q0 / q
    return q, state.a


def compact_geom(reference: dict, candidate: dict, scale: float = 1.0) -> dict[str, float]:
    return H.summarize(reference, candidate, scale, (0.0, 0.0, 0.0))


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    prereg = json.loads(PREREG.read_text())
    heldout = set(prereg["heldout_evaluation"]["chunks"])
    if args.chunk not in heldout:
        raise ValueError(f"{args.chunk} is not a preregistered held-out chunk")
    scales = [float(x) for x in prereg["scale_orbit"]]
    q0 = float(json.loads(CALIB.read_text())["q0_camera_rms"])

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    examples = P.load_chunk_examples(args.chunk)
    scenes = P.scenes_for_chunk(args.chunk)
    raw_model = H.make_encoder(device)
    adapted_model = H.make_encoder(device)
    state = D.GaugeState()
    cleanup = D.install_dimensional_adapter(adapted_model, state)
    rows = []
    try:
        for scene in scenes:
            context_cpu = P.make_context(examples[scene], scene)
            cidx = [int(x) for x in context_cpu["index"][0].tolist()]
            target_cpu = R.make_target(examples[scene], scene, cidx)
            context = H.todev(context_cpu, device)
            target = H.todev(target_cpu, device)

            with torch.inference_mode():
                raw_ref = raw_model(context, global_step=0, deterministic=True, scene_names=[scene])
                raw_rgb = Q.render_gaussians(raw_ref["gaussians"], target, render_chunk=3)

            # Exact-carrier identity sanity: the dimensional wrapper at a=1 must
            # preserve the released checkpoint's native function.
            state.a = 1.0
            with torch.inference_mode():
                identity_ref = adapted_model(context, global_step=0, deterministic=True, scene_names=[scene])
                identity_rgb = Q.render_gaussians(identity_ref["gaussians"], target, render_chunk=3)
            identity_geom = compact_geom(raw_ref, identity_ref, 1.0)
            identity_image = R.aggregate(raw_rgb, identity_rgb)

            q_native, a_native = set_camera_rms_state(state, context, q0)
            with torch.inference_mode():
                camera_ref = adapted_model(context, global_step=0, deterministic=True, scene_names=[scene])
                camera_rgb = Q.render_gaussians(camera_ref["gaussians"], target, render_chunk=3)
            native_geom_drift = compact_geom(raw_ref, camera_ref, 1.0)
            native_rgb_drift = R.aggregate(raw_rgb, camera_rgb)

            row = {
                "scene": scene,
                "chunk": args.chunk,
                "context_indices": cidx,
                "target_indices": [int(x) for x in target_cpu["index"][0].tolist()],
                "q0_camera_rms": q0,
                "camera_rms_native": q_native,
                "native_length_ratio_u": q_native / q0,
                "native_inverse_length_ratio_a": a_native,
                "identity_sanity": {"geometry": identity_geom, "rgb": identity_image},
                "camera_rms_native_drift": {"geometry": native_geom_drift, "rgb": native_rgb_drift},
                "camera_rms_scale_gcg": {},
            }

            for scale in scales:
                scaled_cpu = H.transform(context_cpu, scale)
                scaled_target_cpu = H.transform(target_cpu, scale)
                scaled = H.todev(scaled_cpu, device)
                scaled_target = H.todev(scaled_target_cpu, device)
                q_scaled, a_scaled = set_camera_rms_state(state, scaled, q0)
                with torch.inference_mode():
                    pred = adapted_model(scaled, global_step=0, deterministic=True, scene_names=[scene])
                    rgb = Q.render_gaussians(pred["gaussians"], scaled_target, render_chunk=3)
                row["camera_rms_scale_gcg"][str(scale)] = {
                    "camera_rms": q_scaled,
                    "unit_ratio_a": a_scaled,
                    "expected_a_from_native": a_native / scale,
                    "geometry": compact_geom(camera_ref, pred, scale),
                    "rgb": R.aggregate(camera_rgb, rgb),
                }
                del pred, rgb, scaled, scaled_target

            rows.append(row)
            print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
            del context, target, raw_ref, raw_rgb, identity_ref, identity_rgb, camera_ref, camera_rgb
            torch.cuda.empty_cache()
    finally:
        cleanup()

    OUT.mkdir(parents=True, exist_ok=True)
    obj = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "calibration": str(CALIB.relative_to(ROOT)),
            "chunk": args.chunk,
            "q0_camera_rms": q0,
            "scales": scales,
            "heldout": True,
        },
        "rows": rows,
    }
    path = OUT / f"depthsplat_camera_rms_{Path(args.chunk).stem}.json"
    path.write_text(json.dumps(obj, indent=2) + "\n")
    print(f"RESULT_JSON={path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", required=True)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

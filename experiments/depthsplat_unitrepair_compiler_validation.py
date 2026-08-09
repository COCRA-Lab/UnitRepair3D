#!/usr/bin/env python3
"""Exact implementation-equivalence check: UnitRepair compiler vs manual DepthSplat wrapper.

This is not a thresholded performance experiment.  For one frozen released
checkpoint/input, the declarative compiler-generated repair must reproduce the
established hand-written dimensional wrapper exactly at native, 0.5x, and 2x
world-length gauges.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import experiments.depthsplat_dimensional_render_all as D
import experiments.depthsplat_prevalence_rgb_gcg as RGB
import experiments.depthsplat_prevalence_unit_gcg as P
import experiments.depthsplat_quality as Q
import experiments.run_depthsplat_gcg as H
from src.reconstruction_contracts import full_depthsplat_plan, plan_to_dict
from src.unit_repair import install_repair


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.float()
    bb = b.float()
    return float(torch.sqrt((aa-bb).square().mean()).div(torch.sqrt(bb.square().mean()).clamp_min(1e-12)).item())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float()-b.float()).abs().max().item())


def snapshot(pred: dict, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
    g = pred["gaussians"]
    out = {
        "means": g.means.detach().cpu(),
        "covariances": g.covariances.detach().cpu(),
        "opacities": g.opacities.detach().cpu(),
        "rgb": rgb.detach().cpu(),
    }
    if hasattr(g, "scales"):
        out["scales"] = g.scales.detach().cpu()
    return out


def infer(model, state, context_cpu, target_cpu, scene: str, device: torch.device) -> tuple[dict[str, torch.Tensor], float]:
    context = H.todev(context_cpu, device)
    target = H.todev(target_cpu, device)
    D.set_unit_state(state, context)
    with torch.inference_mode():
        pred = model(context, global_step=0, deterministic=True, scene_names=[scene])
        rgb = Q.render_gaussians(pred["gaussians"], target, render_chunk=3)
    return snapshot(pred, rgb), float(state.a)


def run(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    scenes = P.scenes_for_chunk(args.chunk)
    examples = P.load_chunk_examples(args.chunk)
    scene = scenes[args.scene_offset]
    context = P.make_context(examples[scene], scene)
    context_indices = [int(x) for x in context["index"][0].tolist()]
    target = RGB.make_target(examples[scene], scene, context_indices)
    scales = [1.0, 0.5, 2.0]

    manual_model = H.make_encoder(device)
    manual_state = D.GaugeState()
    manual_cleanup = D.install_dimensional_adapter(manual_model, manual_state)
    manual: dict[float, tuple[dict[str, torch.Tensor], float]] = {}
    try:
        for s in scales:
            xc = context if s == 1.0 else H.transform(context, s)
            xt = target if s == 1.0 else H.transform(target, s)
            manual[s] = infer(manual_model, manual_state, xc, xt, scene, device)
    finally:
        manual_cleanup()
        del manual_model
        torch.cuda.empty_cache()

    torch.manual_seed(0)
    compiled_model = H.make_encoder(device)
    compiled_state = D.GaugeState()
    plan = full_depthsplat_plan(compiled_model)
    installed = install_repair(compiled_model, plan, lambda: compiled_state.a)
    rows = []
    try:
        for s in scales:
            xc = context if s == 1.0 else H.transform(context, s)
            xt = target if s == 1.0 else H.transform(target, s)
            cur, a = infer(compiled_model, compiled_state, xc, xt, scene, device)
            ref, am = manual[s]
            row: dict[str, float] = {"scale": s, "manual_a": am, "compiled_a": a}
            for key in sorted(ref):
                row[f"{key}_rel_l2"] = rel_l2(cur[key], ref[key])
                row[f"{key}_max_abs"] = max_abs(cur[key], ref[key])
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    finally:
        installed.close()

    metric_keys = [k for r in rows for k in r if k.endswith(("_rel_l2", "_max_abs"))]
    all_exact = all(r.get(k, 0.0) == 0.0 for r in rows for k in metric_keys if k in r)
    out = {
        "metadata": {
            "model": "DepthSplat",
            "scene": scene,
            "chunk": args.chunk,
            "checkpoint": "released",
            "purpose": "compiler-vs-manual implementation equivalence",
        },
        "plan": plan_to_dict(plan),
        "rows": rows,
        "all_exact": all_exact,
    }
    path = ROOT / "results" / "depthsplat_unitrepair_compiler_validation.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("RESULT_JSON=" + str(path), flush=True)
    if not all_exact:
        raise SystemExit("compiler/manual mismatch")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", default="000021.torch")
    p.add_argument("--scene-offset", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

#!/usr/bin/env python3
"""Paired native-gauge runtime benchmark for compiled UnitRepair wrappers.

Each invocation loads exactly one released model family in a fresh process to
avoid the third-party repositories' conflicting top-level `src` packages.
Raw and compiled blocks use the same scene/input and `a=1`; the compiler is
installed/removed between blocks. CUDA synchronization brackets every timed
forward. This benchmark measures runtime overhead only; native-value identity is
verified elsewhere by the executable claim ledger.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def block(fn, warmup: int, reps: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def summarize(xs: list[float]) -> dict:
    xs = list(map(float, xs))
    return {
        "n": len(xs),
        "median_ms": statistics.median(xs),
        "mean_ms": statistics.mean(xs),
        "min_ms": min(xs),
        "max_ms": max(xs),
    }


def ds_or_mv(model_name: str, args) -> dict:
    if model_name == "depthsplat":
        import experiments.depthsplat_prevalence_unit_gcg as E
        from src.reconstruction_contracts import full_depthsplat_plan
        from src.unit_repair import install_repair

        examples = E.load_chunk_examples(args.chunk)
        scene = E.scenes_for_chunk(args.chunk)[0]
        context = E.H.todev(E.make_context(examples[scene], scene), torch.device(args.device))
        model = E.H.make_encoder(torch.device(args.device))
        state = {"a": 1.0}

        def infer():
            with torch.inference_mode():
                return model(context, global_step=0, deterministic=True, scene_names=[scene])

        plan = full_depthsplat_plan(model)
        install = lambda: install_repair(model, plan, lambda: state["a"])
    else:
        import experiments.mvsplat_21scene_unit_gcg as E
        from src.reconstruction_contracts import full_mvsplat_plan
        from src.unit_repair import install_repair

        examples = E.load_chunk_examples(args.chunk)
        scene = E.scenes_for_chunk(args.chunk)[0]
        context = E.to_device(E.make_context(examples[scene], scene), torch.device(args.device))
        model = E.H.make_encoder(torch.device(args.device), 2)
        state = {"a": 1.0}

        def infer():
            with torch.inference_mode():
                return model(context, global_step=300000, deterministic=True, visualization_dump={}, scene_names=[scene])

        plan = full_mvsplat_plan(model)
        install = lambda: install_repair(model, plan, lambda: state["a"])

    # ABBA-like blocks reduce one-sided warm-cache/thermal ordering bias.
    raw_a = block(infer, args.warmup, args.reps)
    wrapped = install()
    try:
        compiled_a = block(infer, args.warmup, args.reps)
        compiled_b = block(infer, 1, args.reps)
    finally:
        wrapped.close()
    raw_b = block(infer, 1, args.reps)
    return {
        "model": model_name,
        "scope": "released encoder forward, native gauge a=1",
        "scene": scene,
        "chunk": args.chunk,
        "raw": summarize(raw_a + raw_b),
        "compiled": summarize(compiled_a + compiled_b),
        "raw_samples_ms": raw_a + raw_b,
        "compiled_samples_ms": compiled_a + compiled_b,
        "plan_conversions": plan.conversion_count,
    }


def f4(args) -> dict:
    # Import the already validated F4 experiment, which loads UnitRepair under a
    # private alias before F4Splat takes ownership of the top-level `src` name.
    import experiments.f4splat_21scene_unit_gcg as E
    from src.model.f4splat_hub import F4SplatHubModel

    device = torch.device(args.device)
    examples = E.load_examples(args.chunk)
    scene = E.scenes_for_chunk(args.chunk)[0]
    images, _ = E.context_images(examples[scene], scene)
    images = images.to(device)
    model = F4SplatHubModel.from_pretrained(str(E.MODEL_DIR), token=None).eval().to(device)
    state = {"a": 1.0}
    plan = E.f4_scale_plan(model)

    def infer():
        with torch.inference_mode():
            encoded = model.encode_context(images, frames_chunk_size=8)
            return model.gaussians_from_encoded(encoded, budget_ratio=0.25)

    raw_a = block(infer, args.warmup, args.reps)
    wrapped = E.U.install_repair(model, plan, lambda: state["a"])
    try:
        compiled_a = block(infer, args.warmup, args.reps)
        compiled_b = block(infer, 1, args.reps)
    finally:
        wrapped.close()
    raw_b = block(infer, 1, args.reps)
    return {
        "model": "f4splat",
        "scope": "released encode_context + Gaussian construction, native gauge a=1",
        "scene": scene,
        "chunk": args.chunk,
        "raw": summarize(raw_a + raw_b),
        "compiled": summarize(compiled_a + compiled_b),
        "raw_samples_ms": raw_a + raw_b,
        "compiled_samples_ms": compiled_a + compiled_b,
        "plan_conversions": plan.conversion_count,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["depthsplat", "mvsplat", "f4splat"], required=True)
    p.add_argument("--chunk", default="000021.torch")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=8)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    result = f4(args) if args.model == "f4splat" else ds_or_mv(args.model, args)
    raw = result["raw"]["median_ms"]
    compiled = result["compiled"]["median_ms"]
    result["median_overhead_ms"] = compiled - raw
    result["median_overhead_percent"] = 100.0 * (compiled / raw - 1.0)
    out = ROOT / "results" / f"unitrepair_overhead_{args.model}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("samples_ms")}, indent=2))
    print(f"RESULT_JSON={out}")


if __name__ == "__main__":
    main()

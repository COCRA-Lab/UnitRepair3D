#!/usr/bin/env python3
"""Untyped runtime scan for mixed-dimensional learned interfaces.

This pilot deliberately does NOT read UnitRepair declarative contracts or known
semantic port locations. It captures tensor inputs to runtime modules under a
passive length-unit orbit and fits an integer L^k exponent independently for
each channel. Modules whose input channels split into distinct empirical unit
classes are candidate physical/learned ABI boundaries.

The scanner is diagnostic: an empirical exponent is not a semantic type. It is
used only to generate a small candidate set that must later survive independent
physical boundary certificates.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.unit_trace import expected_exponent_gap, fit_length_exponent  # noqa: E402


def _sample_channel(x: torch.Tensor, channel: int, max_elements: int) -> torch.Tensor:
    dim = 1 if x.ndim >= 2 else 0
    sl = [slice(None)] * x.ndim
    sl[dim] = slice(channel, channel + 1)
    y = x[tuple(sl)].detach().float().reshape(-1).cpu()
    if y.numel() <= max_elements:
        return y
    idx = torch.linspace(0, y.numel() - 1, max_elements, dtype=torch.float64).long()
    return y[idx]


def _first_tensor(args, kwargs):
    for i, x in enumerate(args):
        if torch.is_tensor(x):
            return f"arg{i}", x
    for k, x in kwargs.items():
        if torch.is_tensor(x):
            return f"kw:{k}", x
    return None, None


class RuntimeInputScanner:
    def __init__(self, root: nn.Module, *, max_channels: int = 512, samples_per_channel: int = 512):
        self.root = root
        self.max_channels = int(max_channels)
        self.samples_per_channel = int(samples_per_channel)
        self.handles = []
        self.current = {}
        self.order = []

    def clear(self):
        self.current = {}
        self.order = []

    def install(self):
        for name, module in self.root.named_modules():
            if not name:
                continue

            def make_hook(path):
                def hook(_module, args, kwargs):
                    if path in self.current:
                        return
                    port, x = _first_tensor(args, kwargs)
                    if x is None or x.ndim < 2:
                        return
                    channels = int(x.shape[1])
                    if channels < 2 or channels > self.max_channels:
                        return
                    # Spatial/sequence feature inputs only; tiny parameter-like tensors
                    # are not useful ABI candidates.
                    if x.numel() // max(channels, 1) < 16:
                        return
                    self.order.append(path)
                    self.current[path] = {
                        "port": port,
                        "shape": list(x.shape),
                        "channels": [
                            _sample_channel(x, c, self.samples_per_channel)
                            for c in range(channels)
                        ],
                    }
                return hook

            try:
                h = module.register_forward_pre_hook(make_hook(name), with_kwargs=True)
            except TypeError:
                # Older torch fallback: kwargs are unavailable; targets in current
                # baselines are positional at the scanned boundaries.
                def old_hook(_module, args, path=name):
                    return make_hook(path)(_module, args, {})
                h = module.register_forward_pre_hook(old_hook)
            self.handles.append(h)
        return self

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def load_backend(model_name, device, chunk=None, scene_key=None):
    if model_name == "depthsplat":
        import run_depthsplat_gcg as H
        if chunk is None:
            scene, context = H.load_context(0, 2)
        else:
            import depthsplat_prevalence_unit_gcg as P
            examples = P.load_chunk_examples(chunk)
            if scene_key not in examples:
                raise KeyError(f"scene {scene_key} missing from {chunk}")
            scene = str(scene_key)
            context = P.make_context(examples[scene], scene)
        model = H.make_encoder(device)
        def infer(ctx):
            with torch.inference_mode():
                model(H.todev(ctx, device), global_step=0, deterministic=True, scene_names=[scene])
        return H, scene, context, model, infer
    if model_name == "mvsplat":
        import run_mvsplat_gcg as H
        if chunk is None:
            scene, context = H.load_context(0, 2)
        else:
            import mvsplat_21scene_unit_gcg as R
            examples = R.load_chunk_examples(chunk)
            if scene_key not in examples:
                raise KeyError(f"scene {scene_key} missing from {chunk}")
            scene = str(scene_key)
            context = R.make_context(examples[scene], scene)
        model = H.make_encoder(device, 2)
        def infer(ctx):
            with torch.inference_mode():
                model(H.todev(ctx, device), global_step=300000, deterministic=True,
                      visualization_dump={}, scene_names=[scene])
        return H, scene, context, model, infer
    raise ValueError(model_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat", "mvsplat"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--max-channels", type=int, default=512)
    ap.add_argument("--samples-per-channel", type=int, default=512)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--chunk")
    ap.add_argument("--scene")
    ap.add_argument("--output-tag")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    if (args.chunk is None) != (args.scene is None):
        raise ValueError("--chunk and --scene must be supplied together")
    H, scene, context, model, infer = load_backend(args.model, device, args.chunk, args.scene)

    scanner = RuntimeInputScanner(model, max_channels=args.max_channels,
                                  samples_per_channel=args.samples_per_channel).install()
    captures = []
    try:
        scanner.clear(); infer(context)
        reference = scanner.current
        ref_order = scanner.order
        for s in args.scales:
            scanner.clear(); infer(H.transform(context, s))
            captures.append((float(s), scanner.current))
    finally:
        scanner.close()

    rows = []
    for execution_index, path in enumerate(ref_order):
        r = reference[path]
        if any(path not in cap for _, cap in captures):
            continue
        if any(cap[path]["shape"] != r["shape"] for _, cap in captures):
            continue
        channel_rows = []
        for c, ref in enumerate(r["channels"]):
            obs = [(s, cap[path]["channels"][c]) for s, cap in captures]
            fit = fit_length_exponent(ref, obs)
            l0_gap = expected_exponent_gap(ref, obs, 0)
            channel_rows.append({
                "channel": c,
                "best_fit_exponent": fit.exponent,
                "best_fit_gap": fit.aggregate_gap,
                "fit_margin": fit.margin,
                "l0_gap": l0_gap,
            })
        counts = Counter(x["best_fit_exponent"] for x in channel_rows)
        reliable = [x for x in channel_rows if x["best_fit_gap"] < 0.10 and x["fit_margin"] > 0.15]
        reliable_counts = Counter(x["best_fit_exponent"] for x in reliable)
        nonzero = [x for x in reliable if x["best_fit_exponent"] != 0]
        # Favor clean mixed-dimensional ports: confident L0 majority plus a small
        # number of confident nonzero channels. Penalize globally drifting hidden states.
        clean_l0 = reliable_counts.get(0, 0)
        score = 0.0
        if nonzero and clean_l0:
            score = sum(x["fit_margin"] for x in nonzero) / len(nonzero)
            score *= min(1.0, clean_l0 / max(1, len(channel_rows) / 4))
            score /= max(1.0, len(nonzero) / 4)
        rows.append({
            "execution_index": execution_index,
            "module_path": path,
            "input_port": r["port"],
            "shape": r["shape"],
            "channels": len(channel_rows),
            "best_fit_exponent_counts": dict(sorted(counts.items())),
            "reliable_exponent_counts": dict(sorted(reliable_counts.items())),
            "reliable_nonzero_channels": nonzero,
            "mixed_dimension_score": score,
        })

    ranked = sorted(rows, key=lambda x: (-x["mixed_dimension_score"], x["execution_index"]))
    payload = {
        "metadata": {
            "model": args.model,
            "scene": scene,
            "scales": args.scales,
            "uses_contract_specs": False,
            "uses_known_semantic_port_locations": False,
            "selection_role": "candidate generation only; empirical exponents are not semantic type certificates",
            "captured_modules": len(rows),
        },
        "ranked_candidates": ranked[:args.top],
    }
    suffix = f"_{args.output_tag}" if args.output_tag else ""
    out = ROOT / "results" / f"untyped_interface_scan_{args.model}{suffix}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "result": str(out),
        "captured_modules": len(rows),
        "top": [
            {"rank": i+1, "module_path": x["module_path"], "score": x["mixed_dimension_score"],
             "nonzero": [(c["channel"], c["best_fit_exponent"], round(c["best_fit_gap"], 5))
                         for c in x["reliable_nonzero_channels"][:12]]}
            for i, x in enumerate(ranked[:args.top])
        ],
    }, indent=2))

if __name__ == "__main__":
    main()

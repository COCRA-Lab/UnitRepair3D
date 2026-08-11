#!/usr/bin/env python3
"""Process-isolated F4Splat structured-output candidate generator.

This executable intentionally imports no UnitRepair contract/spec/evaluator module
and does not read a preregistration containing the expected semantic target.
It receives only scene/runtime parameters, probes a passive predicted-world unit
orbit, and emits reliable L^0 siblings under the Gaussian output object as
candidate attributes. Semantic L^k assignment and acceptance happen in a
separate parent/evaluator process after this program exits.
"""
from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
F4 = ROOT / "third_party" / "f4splat"
MODEL_DIR = F4 / "hub" / "f4splat" / "re10k-2view"
DATA = ROOT / "external_data" / "depthsplat" / "dl3dv_480p_test_large" / "test"
sys.path.insert(0, str(F4))

from src.model.f4splat_hub import F4SplatEncodedContext, F4SplatHubModel  # noqa: E402

# Load only the generic empirical exponent fitter by file identity to avoid the
# project/F4Splat top-level `src` package collision. This module has no semantic
# reconstruction contract table.
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("ur3d_unit_trace_untyped", ROOT / "src" / "unit_trace.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("failed to load unit_trace fitter")
_ut = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _ut
_spec.loader.exec_module(_ut)
fit_length_exponent = _ut.fit_length_exponent


def decode(raw: torch.Tensor) -> torch.Tensor:
    return pil_to_tensor(Image.open(BytesIO(raw.numpy().tobytes())).convert("RGB")).float() / 255.0


def load_example(chunk: str, scene: str) -> dict:
    payload = torch.load(DATA / chunk, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        payload = [payload]
    for row in payload:
        if row.get("key") == scene:
            return row
    raise KeyError(f"scene {scene} missing from {chunk}")


def context_images(example: dict, indices: list[int]) -> torch.Tensor:
    images = torch.stack([decode(example["images"][i]) for i in indices])
    return F.interpolate(images, size=(256, 256), mode="bilinear", align_corners=False)


def scaled_encoded(encoded, scale: float):
    original_point_fn = encoded.point_fn

    def point_fn(feat, *args, **kwargs):
        return original_point_fn(feat, *args, **kwargs) * scale

    backbone_outputs = dict(encoded.backbone_outputs)
    extrinsics_w2c = backbone_outputs["extrinsics_w2c"].clone()
    extrinsics_w2c[..., :3, 3] *= scale
    backbone_outputs["extrinsics_w2c"] = extrinsics_w2c
    return F4SplatEncodedContext(
        features=encoded.features,
        backbone_outputs=backbone_outputs,
        point_fn=point_fn,
        gs_params_fn=encoded.gs_params_fn,
        densification_score_chunk=encoded.densification_score_chunk,
        threshold_maps=encoded.threshold_maps,
        num_gs_maps=encoded.num_gs_maps,
        image_shape=encoded.image_shape,
        num_views=encoded.num_views,
    )


def flatten(obj, path=(), depth=0, seen=None):
    """Generic public-structure tensor traversal; no target attribute names."""
    if seen is None:
        seen = set()
    if depth > 8 or id(obj) in seen:
        return []
    if torch.is_tensor(obj):
        return [(path, obj)]
    if isinstance(obj, (str, int, float, bool, type(None))):
        return []
    seen.add(id(obj))
    out = []
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj)
    elif hasattr(obj, "__dataclass_fields__"):
        items = ((name, getattr(obj, name)) for name in obj.__dataclass_fields__)
    elif hasattr(obj, "_fields"):
        items = ((name, getattr(obj, name)) for name in obj._fields)
    elif hasattr(obj, "__dict__"):
        items = ((name, value) for name, value in vars(obj).items() if not str(name).startswith("_"))
    else:
        return []
    for key, value in items:
        if callable(value):
            continue
        out += flatten(value, path + (key,), depth + 1, seen)
    return out


def sample(t: torch.Tensor, n: int = 2048) -> torch.Tensor:
    x = t.detach().float().reshape(-1).cpu()
    if x.numel() <= n:
        return x
    return x[:: max(1, x.numel() // n)][:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--context-indices", type=int, nargs="+", required=True)
    ap.add_argument("--scales", type=float, nargs="+", required=True)
    ap.add_argument("--budget-ratio", type=float, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    example = load_example(args.chunk, args.scene)
    images = context_images(example, list(args.context_indices)).to(device)
    model = F4SplatHubModel.from_pretrained(str(MODEL_DIR), token=None).eval().to(device)
    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)
        reference = model.gaussians_from_encoded(encoded, budget_ratio=args.budget_ratio)
        scaled = {
            float(s): model.gaussians_from_encoded(scaled_encoded(encoded, float(s)), budget_ratio=args.budget_ratio)
            for s in args.scales
        }

    base = {p: t for p, t in flatten(reference)}
    observations = {s: {p: t for p, t in flatten(scene)} for s, scene in scaled.items()}
    rows = []
    # Candidate scope is the public Gaussian object. We do not name or prefer a
    # target sibling attribute; every direct tensor attribute is treated equally.
    for path, tensor in base.items():
        if not (len(path) == 3 and str(path[0]) == "gaussians" and int(path[1]) == 0):
            continue
        if not all(path in observations[s] and observations[s][path].shape == tensor.shape for s in scaled):
            continue
        fit = fit_length_exponent(sample(tensor), [(s, sample(observations[s][path])) for s in scaled])
        rows.append({
            "path": [str(x) if not isinstance(x, int) else x for x in path],
            "attribute": str(path[-1]),
            "best_fit_exponent": fit.exponent,
            "best_fit_gap": fit.aggregate_gap,
            "fit_margin": fit.margin,
        })
    generated = sorted(
        row["attribute"] for row in rows
        if row["best_fit_exponent"] == 0 and row["best_fit_gap"] < 0.05 and row["fit_margin"] > 0.15
    )
    payload = {
        "metadata": {
            "model": "F4Splat released re10k-2view",
            "chunk": args.chunk,
            "scene": args.scene,
            "context_indices": list(args.context_indices),
            "scales": list(args.scales),
            "budget_ratio": args.budget_ratio,
            "imports_unitrepair_contracts": False,
            "reads_expected_candidate_set": False,
            "role": "candidate generation only",
        },
        "leaf_orbits": rows,
        "generated_candidate_attributes": generated,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(out), "generated": generated}, indent=2))

if __name__ == "__main__":
    main()

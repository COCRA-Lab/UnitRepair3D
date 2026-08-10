#!/usr/bin/env python3
"""Third-architecture UnitGauge3D validation on the fixed 21-scene manifest.

F4Splat differs structurally from DepthSplat/MVSplat: its pose-free backbone
chooses an internal world gauge, while the released Gaussian head emits an
absolute numeric size `0.001 * softplus(...)`.  We intervene passively at the
backbone->Gaussian boundary by scaling predicted 3D points and camera
translations by s.  Means already inherit this L^1 action; Gaussian sizes do
not.  The generic UnitRepair compiler is therefore contracted to repair only
the `scales` output path of the complete `encoder.postprocess_3dgs` interface.

The 21 scenes and seven chunks are inherited unchanged from
`dl3dv_prevalence_manifest.json`; only the two official context views are used.
Acceptance thresholds are fixed here before this expanded run:
  raw scale error after undo > 0.20,
  compiled scale error after undo < 1e-6,
  raw render MAE > 0.01,
  compiled render MAE < 1e-5.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
F4 = ROOT / "third_party" / "f4splat"
MODEL_DIR = F4 / "hub" / "f4splat" / "re10k-2view"
DATA = ROOT / "external_data" / "depthsplat" / "dl3dv_480p_test_large" / "test"
MANIFEST = ROOT / "experiments" / "dl3dv_prevalence_manifest.json"
EVAL_INDEX = ROOT / "third_party" / "depthsplat" / "assets" / "dl3dv_start_0_distance_50_ctx_2v_video_0_50.json"

# F4Splat and this project both use a top-level package named `src`.  Load the
# generic compiler by file identity before putting F4Splat first on sys.path;
# unit_repair.py deliberately has no project-relative imports.
_spec = importlib.util.spec_from_file_location("unitgauge_unit_repair", ROOT / "src" / "unit_repair.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("failed to load UnitRepair compiler")
U = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = U
_spec.loader.exec_module(U)

sys.path.insert(0, str(F4))
from experiments.probe_f4splat_internal_unit_gcg import (  # noqa: E402
    mae,
    psnr,
    rel_l2,
    render,
    scaled_encoded,
)

THRESHOLDS = {
    "raw_scales_rel_l2_after_undo_min": 0.20,
    "compiled_scales_rel_l2_after_undo_max": 1e-6,
    "raw_render_mae_min": 0.01,
    "compiled_render_mae_max": 1e-5,
}


def decode(raw: torch.Tensor) -> torch.Tensor:
    return pil_to_tensor(Image.open(BytesIO(raw.numpy().tobytes())).convert("RGB")).float() / 255.0


def load_examples(chunk: str) -> dict[str, dict]:
    payload = torch.load(DATA / chunk, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        payload = [payload]
    out = {}
    for x in payload:
        key = x.get("key")
        if not isinstance(key, str):
            raise ValueError(f"missing string key in {chunk}")
        out[key] = x
    return out


def scenes_for_chunk(chunk: str) -> list[str]:
    index = json.loads((DATA / "index.json").read_text())
    scenes = [k for k, v in index.items() if v == chunk]
    if len(scenes) != 3:
        raise ValueError(f"expected exactly 3 scenes in {chunk}, got {len(scenes)}")
    return scenes


def context_images(example: dict, scene: str) -> tuple[torch.Tensor, list[int]]:
    evaluation = json.loads(EVAL_INDEX.read_text())
    inds = [int(x) for x in evaluation[scene]["context"]]
    if len(inds) != 2:
        raise ValueError(f"expected two official context views for {scene}: {inds}")
    images = torch.stack([decode(example["images"][i]) for i in inds])
    images = F.interpolate(images, size=(256, 256), mode="bilinear", align_corners=False)
    return images, inds


def f4_scale_plan(model):
    contract = U.ModuleContract(
        name="f4splat_gaussian_scales",
        module_path="encoder",
        method_name="postprocess_3dgs",
        output_paths=(
            U.OutputPathRule(
                path=(0, "*", "scales"),
                exponent=1,
                label="gaussian_scales",
            ),
        ),
        trace_nodes=("f4splat_gaussian_scales",),
        repair_group="f4splat_gaussian_size",
    )
    return U.synthesize_plan((contract,), source="F4Splat L^1 Gaussian-size contract")


def raw_for_scale(model, encoded, scene0, render0, target0, intr0, scale: float, args) -> dict:
    with torch.inference_mode():
        enc_s = scaled_encoded(encoded, scale)
        scene = model.gaussians_from_encoded(enc_s, budget_ratio=args.budget_ratio)
        target, intr = model.make_trajectory(scene, num_frames=args.num_frames, trajectory="interpolate")
        image = render(model, scene, target, intr, unit_scale=scale)
    g0, g = scene0.gaussians[0], scene.gaussians[0]
    return {
        "means_rel_l2_after_undo": rel_l2(g.means / scale, g0.means),
        "scales_rel_l2_after_undo": rel_l2(g.scales / scale, g0.scales),
        "opacity_rel_l2": rel_l2(g.opacities, g0.opacities),
        "target_translation_rel_l2_after_undo": rel_l2(target[..., :3, 3] / scale, target0[..., :3, 3]),
        "render_mae": mae(image, render0),
        "render_psnr": psnr(image, render0),
    }


def compiled_for_scale(model, encoded, scene0, render0, target0, scale: float, args, state: dict) -> dict:
    state["a"] = 1.0 / float(scale)
    with torch.inference_mode():
        enc_s = scaled_encoded(encoded, scale)
        scene = model.gaussians_from_encoded(enc_s, budget_ratio=args.budget_ratio)
        target, intr = model.make_trajectory(scene, num_frames=args.num_frames, trajectory="interpolate")
        image = render(model, scene, target, intr, unit_scale=scale)
    g0, g = scene0.gaussians[0], scene.gaussians[0]
    return {
        "means_rel_l2_after_undo": rel_l2(g.means / scale, g0.means),
        "scales_rel_l2_after_undo": rel_l2(g.scales / scale, g0.scales),
        "opacity_rel_l2": rel_l2(g.opacities, g0.opacities),
        "target_translation_rel_l2_after_undo": rel_l2(target[..., :3, 3] / scale, target0[..., :3, 3]),
        "render_mae": mae(image, render0),
        "render_psnr": psnr(image, render0),
    }


def run(args):
    from src.model.f4splat_hub import F4SplatHubModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    manifest_path = MANIFEST if args.manifest is None else ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text())
    allowed = {x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed:
        raise ValueError(f"{args.chunk} is not in frozen manifest {manifest_path.name}")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    model = F4SplatHubModel.from_pretrained(str(MODEL_DIR), token=None).eval().to(device)
    examples = load_examples(args.chunk)
    scenes = scenes_for_chunk(args.chunk)
    if set(examples) != set(scenes):
        raise ValueError("chunk payload/index scene mismatch")

    state = {"a": 1.0}
    rows = []
    for scene_name in scenes:
        images_cpu, context_inds = context_images(examples[scene_name], scene_name)
        images = images_cpu.to(device)
        with torch.inference_mode():
            encoded = model.encode_context(images, frames_chunk_size=8)
            scene0 = model.gaussians_from_encoded(encoded, budget_ratio=args.budget_ratio)
            target0, intr0 = model.make_trajectory(scene0, num_frames=args.num_frames, trajectory="interpolate")
            render0 = render(model, scene0, target0, intr0, unit_scale=1.0)

        raw = {str(float(s)): raw_for_scale(model, encoded, scene0, render0, target0, intr0, float(s), args) for s in args.scales}

        installed = U.install_repair(model, f4_scale_plan(model), lambda: state["a"])
        try:
            state["a"] = 1.0
            with torch.inference_mode():
                native_compiled = model.gaussians_from_encoded(encoded, budget_ratio=args.budget_ratio)
            native_identity = {
                "means_max_abs": float((native_compiled.gaussians[0].means - scene0.gaussians[0].means).abs().max().item()),
                "scales_max_abs": float((native_compiled.gaussians[0].scales - scene0.gaussians[0].scales).abs().max().item()),
                "opacity_max_abs": float((native_compiled.gaussians[0].opacities - scene0.gaussians[0].opacities).abs().max().item()),
            }
            compiled = {str(float(s)): compiled_for_scale(model, encoded, scene0, render0, target0, float(s), args, state) for s in args.scales}
        finally:
            installed.close()

        checks = {}
        for key in raw:
            r, c = raw[key], compiled[key]
            checks[key] = {
                "raw_scale_failure": r["scales_rel_l2_after_undo"] > THRESHOLDS["raw_scales_rel_l2_after_undo_min"],
                "compiled_scale_success": c["scales_rel_l2_after_undo"] < THRESHOLDS["compiled_scales_rel_l2_after_undo_max"],
                "raw_render_failure": r["render_mae"] > THRESHOLDS["raw_render_mae_min"],
                "compiled_render_success": c["render_mae"] < THRESHOLDS["compiled_render_mae_max"],
            }
        row = {
            "scene": scene_name,
            "chunk": args.chunk,
            "context_indices": context_inds,
            "native_identity": native_identity,
            "raw": raw,
            "compiled": compiled,
            "checks": checks,
        }
        rows.append(row)
        print(json.dumps({"event": "scene_done", **row}, sort_keys=True), flush=True)
        del encoded, scene0, render0, images
        torch.cuda.empty_cache()

    out = {
        "metadata": {
            "model": "NVlabs/F4Splat re10k-2view released checkpoint",
            "model_dir": str(MODEL_DIR.relative_to(ROOT)),
            "dataset": "haofeixu/dl3dv-480p-chunks:test",
            "manifest": str(manifest_path.relative_to(ROOT)),
            "chunk": args.chunk,
            "scales": [float(s) for s in args.scales],
            "budget_ratio": args.budget_ratio,
            "num_frames": args.num_frames,
            "protocol": "internal backbone world-gauge reparameterization",
            "repair": "UnitRepair compiler on encoder.postprocess_3dgs scales output L^1",
            "thresholds": THRESHOLDS,
            "output_namespace": args.output_namespace,
        },
        "rows": rows,
    }
    out_dir = ROOT / "results" / "f4splat_21scene" if args.output_namespace is None else ROOT / "results" / args.output_namespace / "f4splat"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"f4splat_compiled_{args.chunk.removesuffix('.torch')}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RESULT_JSON={path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", required=True)
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 2.0])
    p.add_argument("--budget-ratio", type=float, default=0.25)
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-namespace", default=None, help="isolate manifest/scale extensions under results/<namespace>/f4splat")
    p.add_argument("--manifest", default=None, help="repo-relative frozen manifest; defaults to the original 21-scene manifest")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

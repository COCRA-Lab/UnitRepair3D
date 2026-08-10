#!/usr/bin/env python3
"""94-scene ACID cross-dataset passive-unit study.

The ACID scene set and thresholds are frozen in
``experiments/acid_94scene_unit_prereg.json`` before any model forward pass.
DepthSplat and MVSplat run raw -> install UnitRepair -> exact native-identity
check -> compiled in one process per chunk. F4Splat reuses its already validated
combined raw/native/compiled runner after patching only the frozen ACID data
adapter and scene list.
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

MANIFEST = ROOT / "experiments" / "acid_94scene_manifest.json"
PREREG = ROOT / "experiments" / "acid_94scene_unit_prereg.json"
DATA = ROOT / "external_data" / "acid_mirror_discovery" / "test"
EVAL_INDEX = ROOT / "third_party" / "mvsplat" / "assets" / "evaluation_index_acid.json"
OUT_BASE = ROOT / "results" / "acid_94scene"
LOCKED_MANIFEST_SHA = "ab7d0605a9c37bdd8b6d06671d0837bcbba79767e2b8207a9fc77022b2a59c7e"
LOCKED_PREREG_SHA = "82afe84978ffa54fef56aa310dde14225592d484632656fe207ac2d8f80cb9cf"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_protocol() -> tuple[dict, dict]:
    if sha256(MANIFEST) != LOCKED_MANIFEST_SHA:
        raise RuntimeError("ACID 94-scene manifest changed after freeze")
    if sha256(PREREG) != LOCKED_PREREG_SHA:
        raise RuntimeError("ACID 94-scene preregistration changed after freeze")
    manifest, pre = json.loads(MANIFEST.read_text()), json.loads(PREREG.read_text())
    if len(manifest["scenes"]) != 94 or len(manifest["chunks"]) != 20:
        raise RuntimeError("ACID manifest cardinality mismatch")
    return manifest, pre


def scenes_for_chunk(manifest: dict, chunk: str) -> list[str]:
    for row in manifest["chunks"]:
        if row["file"] == chunk:
            return [str(x) for x in row["scene_keys"]]
    raise KeyError(f"chunk {chunk!r} outside frozen ACID manifest")


def load_examples(manifest: dict, chunk: str) -> dict[str, dict]:
    wanted = set(scenes_for_chunk(manifest, chunk))
    payload = torch.load(DATA / chunk, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        payload = [payload]
    out = {str(x["key"]): x for x in payload if str(x.get("key")) in wanted}
    if set(out) != wanted:
        raise RuntimeError(f"ACID selected-scene payload mismatch for {chunk}")
    return out


def exact_targets(scene: str) -> list[int]:
    row = json.loads(EVAL_INDEX.read_text())[scene]
    result = [int(x) for x in row["target"]]
    if len(result) != 3:
        raise RuntimeError(f"frozen ACID target count changed for {scene}: {result}")
    return result


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def all_zero(d: dict[str, float]) -> bool:
    return all(float(v) == 0.0 for v in d.values())


def run_depthsplat(args, manifest: dict, pre: dict) -> Path:
    import experiments.depthsplat_prevalence_rgb_gcg as R
    import experiments.depthsplat_prevalence_unit_gcg as P
    import experiments.depthsplat_dimensional_render_all as D
    import experiments.depthsplat_quality as Q
    import experiments.depthsplat_re10k_unit_gcg as RE
    import experiments.run_depthsplat_gcg as H
    from src.reconstruction_contracts import full_depthsplat_plan
    from src.unit_repair import install_repair

    spec = pre["models"]["DepthSplat-RE10K"]
    checkpoint = ROOT / spec["checkpoint"]
    if sha256(checkpoint) != spec["checkpoint_sha256"]:
        raise RuntimeError("DepthSplat RE10K checkpoint hash mismatch")

    # Only dataset/checkpoint-native conventions change. Core model/repair code is reused.
    P.DATA = DATA
    P.MANIFEST = MANIFEST
    P.EVAL_INDEX = EVAL_INDEX
    P.IMAGE_SHAPE = tuple(spec["image_shape"])
    P.REFERENCE_NEAR = float(spec["near"])
    P.REFERENCE_FAR = float(spec["far"])
    D.REF_INV_SPAN = 1.0 / P.REFERENCE_NEAR - 1.0 / P.REFERENCE_FAR
    R.selected_target_indices = lambda scene, context_indices: exact_targets(scene)

    scenes = scenes_for_chunk(manifest, args.chunk)
    examples = load_examples(manifest, args.chunk)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    model = RE.make_encoder().eval().to(device)
    state = D.GaugeState()
    thresholds = spec
    rows = []

    def infer(context_cpu: dict, scene: str, compiled: bool):
        context = H.todev(context_cpu, device)
        if compiled:
            D.set_unit_state(state, context)
        else:
            state.a = 1.0
        with torch.inference_mode():
            pred = model(context, global_step=0, deterministic=True, scene_names=[scene])
        return pred, context, float(state.a)

    for scene in scenes:
        example = examples[scene]
        context_cpu = P.make_context(example, scene)
        context_indices = [int(x) for x in context_cpu["index"][0].tolist()]
        target_cpu = R.make_target(example, scene, context_indices)
        target = H.todev(target_cpu, device)

        ref, context, _ = infer(context_cpu, scene, False)
        with torch.inference_mode():
            ref_rgb = Q.render_gaussians(ref["gaussians"], target, render_chunk=3)
        raw = {}
        for s in [float(x) for x in pre["unit_scales"]]:
            c_s = H.transform(context_cpu, s)
            t_s = H.transform(target_cpu, s)
            pred, c_dev, a = infer(c_s, scene, False)
            with torch.inference_mode():
                rgb = Q.render_gaussians(pred["gaussians"], H.todev(t_s, device), render_chunk=3)
            m = R.aggregate(ref_rgb, rgb)
            m.update({
                "depth_relative_mae": H.load_local_gcg_module().depth_gcg(ref["depths"], pred["depths"], H.pure_scale if False else None) if False else None,
                "unit_ratio_a": a,
            })
            # Geometry readouts use the already-established scale undo directly.
            m["depth_rel_l2_after_undo"] = float(torch.linalg.vector_norm((pred["depths"] / s - ref["depths"]).float().reshape(-1)) / torch.linalg.vector_norm(ref["depths"].float().reshape(-1)).clamp_min(1e-12))
            m["means_rel_l2_after_undo"] = float(torch.linalg.vector_norm((pred["gaussians"].means / s - ref["gaussians"].means).float().reshape(-1)) / torch.linalg.vector_norm(ref["gaussians"].means.float().reshape(-1)).clamp_min(1e-12))
            m["cov_rel_l2_after_undo"] = float(torch.linalg.vector_norm((pred["gaussians"].covariances / (s * s) - ref["gaussians"].covariances).float().reshape(-1)) / torch.linalg.vector_norm(ref["gaussians"].covariances.float().reshape(-1)).clamp_min(1e-12))
            raw[str(s)] = m
            del pred, c_dev, rgb

        installed = install_repair(model, full_depthsplat_plan(model), lambda: state.a)
        try:
            native, native_context, _ = infer(context_cpu, scene, True)
            with torch.inference_mode():
                native_rgb = Q.render_gaussians(native["gaussians"], target, render_chunk=3)
            identity = {
                "depth_max_abs": max_abs(native["depths"], ref["depths"]),
                "means_max_abs": max_abs(native["gaussians"].means, ref["gaussians"].means),
                "covariances_max_abs": max_abs(native["gaussians"].covariances, ref["gaussians"].covariances),
                "opacities_max_abs": max_abs(native["gaussians"].opacities, ref["gaussians"].opacities),
                "rgb_max_abs": max_abs(native_rgb, ref_rgb),
            }
            compiled = {}
            for s in [float(x) for x in pre["unit_scales"]]:
                c_s = H.transform(context_cpu, s)
                t_s = H.transform(target_cpu, s)
                pred, c_dev, a = infer(c_s, scene, True)
                with torch.inference_mode():
                    rgb = Q.render_gaussians(pred["gaussians"], H.todev(t_s, device), render_chunk=3)
                m = R.aggregate(ref_rgb, rgb)
                m["unit_ratio_a"] = a
                m["expected_a"] = 1.0 / s
                m["depth_rel_l2_after_undo"] = float(torch.linalg.vector_norm((pred["depths"] / s - ref["depths"]).float().reshape(-1)) / torch.linalg.vector_norm(ref["depths"].float().reshape(-1)).clamp_min(1e-12))
                m["means_rel_l2_after_undo"] = float(torch.linalg.vector_norm((pred["gaussians"].means / s - ref["gaussians"].means).float().reshape(-1)) / torch.linalg.vector_norm(ref["gaussians"].means.float().reshape(-1)).clamp_min(1e-12))
                m["cov_rel_l2_after_undo"] = float(torch.linalg.vector_norm((pred["gaussians"].covariances / (s * s) - ref["gaussians"].covariances).float().reshape(-1)) / torch.linalg.vector_norm(ref["gaussians"].covariances.float().reshape(-1)).clamp_min(1e-12))
                compiled[str(s)] = m
                del pred, c_dev, rgb
        finally:
            installed.close()

        checks = {
            key: {
                "raw_rgb_failure": raw[key]["mae_mean"] > float(thresholds["raw_rgb_failure_mae_gt"]),
                "compiled_rgb_success": compiled[key]["mae_mean"] < float(thresholds["compiled_rgb_success_mae_lt"]),
            }
            for key in raw
        }
        rows.append({
            "scene": scene,
            "chunk": args.chunk,
            "context_indices": context_indices,
            "target_indices": exact_targets(scene),
            "native_identity": identity,
            "native_identity_exact": all_zero(identity),
            "raw": raw,
            "compiled": compiled,
            "checks": checks,
        })
        print(json.dumps({"event": "scene_done", "model": "depthsplat", "scene": scene, "native_identity_exact": all_zero(identity), "checks": checks}, sort_keys=True), flush=True)
        del ref, context, ref_rgb, native, native_context, native_rgb, target
        torch.cuda.empty_cache()

    result = {
        "metadata": {
            "model": "DepthSplat released RE10K base checkpoint",
            "dataset": "ACID third-party mirror with upstream evaluation-index compatibility certificate",
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "manifest_sha256": sha256(MANIFEST),
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": sha256(PREREG),
            "chunk": args.chunk,
            "checkpoint": spec["checkpoint"],
            "checkpoint_sha256": sha256(checkpoint),
            "image_shape": spec["image_shape"],
            "near": spec["near"], "far": spec["far"],
            "scales": pre["unit_scales"],
            "protocol_role": pre["scientific_role"],
        },
        "rows": rows,
    }
    out_dir = OUT_BASE / "depthsplat"; out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"depthsplat_combined_{args.chunk.removesuffix('.torch')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def run_mvsplat(args, manifest: dict, pre: dict) -> Path:
    import experiments.mvsplat_21scene_unit_gcg as R
    import experiments.mvsplat_dimensional_render_all as MR
    import experiments.run_mvsplat_gcg as H
    from src.reconstruction_contracts import full_mvsplat_plan
    from src.unit_repair import install_repair

    spec = pre["models"]["MVSplat-RE10K"]
    checkpoint = ROOT / spec["checkpoint"]
    if sha256(checkpoint) != spec["checkpoint_sha256"]:
        raise RuntimeError("MVSplat RE10K checkpoint hash mismatch")
    R.DATA = DATA; R.MANIFEST = MANIFEST; R.EVAL_INDEX = EVAL_INDEX
    R.IMAGE_SHAPE = tuple(spec["image_shape"]); R.NEAR = float(spec["near"]); R.FAR = float(spec["far"])
    MR.REF_INV_SPAN = 1.0 / R.NEAR - 1.0 / R.FAR
    R.selected_targets = lambda scene, context_indices: exact_targets(scene)

    device = torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    scenes = scenes_for_chunk(manifest, args.chunk); examples = load_examples(manifest, args.chunk)
    encoder = H.make_encoder(device, 2)
    raw_state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    enc_state = {k[len("encoder.") :]: v for k, v in raw_state.items() if k.startswith("encoder.")}
    loaded = encoder.load_state_dict(enc_state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError((loaded.missing_keys, loaded.unexpected_keys))
    state = MR.UnitState(); rows = []

    def infer(context_cpu: dict, scene: str, compiled: bool):
        context = R.to_device(context_cpu, device)
        MR.set_state(state, context, compiled)
        dump = {}
        with torch.inference_mode():
            g = encoder(context, global_step=300000, deterministic=True, visualization_dump=dump, scene_names=[scene])
        return g, dump["depth"], float(state.a)

    for scene in scenes:
        example = examples[scene]
        context = R.make_context(example, scene)
        ci = [int(x) for x in context["index"][0].tolist()]
        target = R.make_target(example, scene, ci)
        ref_g, ref_depth, _ = infer(context, scene, False)
        with torch.inference_mode(): ref_rgb = MR.render_all(ref_g, target, device, render_chunk=3)
        raw = {}
        for s in [float(x) for x in pre["unit_scales"]]:
            g, depth, a = infer(R.transform(context, s), scene, False)
            with torch.inference_mode(): rgb = MR.render_all(g, R.transform(target, s), device, render_chunk=3)
            raw[str(s)] = {
                "depth_rel_l2_after_undo": R.rel_l2(depth / s, ref_depth),
                "means_rel_l2_after_undo": R.rel_l2(g.means / s, ref_g.means),
                "cov_rel_l2_after_undo": R.rel_l2(g.covariances / (s * s), ref_g.covariances),
                "opacity_rel_l2": R.rel_l2(g.opacities, ref_g.opacities), "unit_ratio_a": a,
                **R.rgb_metrics(ref_rgb, rgb),
            }
            del g, depth, rgb
        installed = install_repair(encoder, full_mvsplat_plan(encoder), lambda: state.a)
        try:
            ng, nd, _ = infer(context, scene, True)
            with torch.inference_mode(): nrgb = MR.render_all(ng, target, device, render_chunk=3)
            identity = {
                "depth_max_abs": max_abs(nd, ref_depth), "means_max_abs": max_abs(ng.means, ref_g.means),
                "covariances_max_abs": max_abs(ng.covariances, ref_g.covariances),
                "opacities_max_abs": max_abs(ng.opacities, ref_g.opacities), "rgb_max_abs": max_abs(nrgb, ref_rgb),
            }
            compiled = {}
            for s in [float(x) for x in pre["unit_scales"]]:
                g, depth, a = infer(R.transform(context, s), scene, True)
                with torch.inference_mode(): rgb = MR.render_all(g, R.transform(target, s), device, render_chunk=3)
                compiled[str(s)] = {
                    "depth_rel_l2_after_undo": R.rel_l2(depth / s, ref_depth),
                    "means_rel_l2_after_undo": R.rel_l2(g.means / s, ref_g.means),
                    "cov_rel_l2_after_undo": R.rel_l2(g.covariances / (s * s), ref_g.covariances),
                    "opacity_rel_l2": R.rel_l2(g.opacities, ref_g.opacities), "unit_ratio_a": a, "expected_a": 1.0 / s,
                    **R.rgb_metrics(ref_rgb, rgb),
                }
                del g, depth, rgb
        finally:
            installed.close()
        checks = {key: {"raw_rgb_failure": raw[key]["rgb_mae_mean"] > float(spec["raw_rgb_failure_mae_gt"]), "compiled_rgb_success": compiled[key]["rgb_mae_mean"] < float(spec["compiled_rgb_success_mae_lt"])} for key in raw}
        rows.append({"scene": scene, "chunk": args.chunk, "context_indices": ci, "target_indices": exact_targets(scene), "native_identity": identity, "native_identity_exact": all_zero(identity), "raw": raw, "compiled": compiled, "checks": checks})
        print(json.dumps({"event":"scene_done","model":"mvsplat","scene":scene,"native_identity_exact":all_zero(identity),"checks":checks},sort_keys=True),flush=True)
        del ref_g, ref_depth, ref_rgb, ng, nd, nrgb
        torch.cuda.empty_cache()

    result={"metadata":{"model":"MVSplat released RE10K checkpoint","dataset":"ACID third-party mirror with upstream evaluation-index compatibility certificate","manifest":str(MANIFEST.relative_to(ROOT)),"manifest_sha256":sha256(MANIFEST),"preregistration":str(PREREG.relative_to(ROOT)),"preregistration_sha256":sha256(PREREG),"chunk":args.chunk,"checkpoint":spec["checkpoint"],"checkpoint_sha256":sha256(checkpoint),"image_shape":spec["image_shape"],"near":spec["near"],"far":spec["far"],"scales":pre["unit_scales"],"protocol_role":pre["scientific_role"]},"rows":rows}
    out_dir=OUT_BASE/"mvsplat"; out_dir.mkdir(parents=True,exist_ok=True); path=out_dir/f"mvsplat_combined_{args.chunk.removesuffix('.torch')}.json"; path.write_text(json.dumps(result,indent=2)+"\n"); return path


def run_f4splat(args, manifest: dict, pre: dict) -> Path:
    import experiments.f4splat_21scene_unit_gcg as R
    spec = pre["models"]["F4Splat-RE10K"]
    checkpoint = ROOT / spec["checkpoint"]
    if sha256(checkpoint) != spec["checkpoint_sha256"]: raise RuntimeError("F4Splat checkpoint hash mismatch")
    R.DATA = DATA; R.EVAL_INDEX = EVAL_INDEX
    selected = scenes_for_chunk(manifest, args.chunk)
    R.scenes_for_chunk = lambda chunk: list(selected)
    R.load_examples = lambda chunk: load_examples(manifest, chunk)
    R.run(SimpleNamespace(chunk=args.chunk, scales=[float(x) for x in pre["unit_scales"]], budget_ratio=0.25, num_frames=8, device=args.device, output_namespace="acid_94scene", manifest="experiments/acid_94scene_manifest.json"))
    path = OUT_BASE / "f4splat" / f"f4splat_compiled_{args.chunk.removesuffix('.torch')}.json"
    result = json.loads(path.read_text())
    result["metadata"].update({"dataset":"ACID third-party mirror with upstream evaluation-index compatibility certificate","manifest_sha256":sha256(MANIFEST),"preregistration":str(PREREG.relative_to(ROOT)),"preregistration_sha256":sha256(PREREG),"checkpoint":spec["checkpoint"],"checkpoint_sha256":sha256(checkpoint),"protocol_role":pre["scientific_role"]})
    path.write_text(json.dumps(result,indent=2)+"\n")
    return path


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--model",choices=["depthsplat","mvsplat","f4splat"],required=True); ap.add_argument("--chunk",required=True); ap.add_argument("--device",default="cuda:0"); args=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    manifest,pre=load_protocol(); allowed={x["file"] for x in manifest["chunks"]}
    if args.chunk not in allowed: raise ValueError(f"chunk {args.chunk!r} outside ACID manifest")
    path={"depthsplat":run_depthsplat,"mvsplat":run_mvsplat,"f4splat":run_f4splat}[args.model](args,manifest,pre)
    print(f"RESULT_JSON={path}",flush=True)


if __name__ == "__main__": main()

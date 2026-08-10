#!/usr/bin/env python3
"""Run one scene from the frozen multi-scene semantic-port replication.

Protocol: experiments/port_location_multiscene_replication_prereg.json.
The experiment does not discover or tune candidate sets. It repeats already
established source-derived location hypotheses on new, prospectively frozen
physical scenes, preserving exponents, unit actions, and boundary thresholds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "port_location_multiscene_replication_prereg.json"
LOCKED_SHA = "038a26337b489fec3b3cbc68dc0f8c6772e90bd2a94a636b57c9187edc067202"
OUT_DIR = ROOT / "results" / "port_location_multiscene"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_protocol(model_name: str, scene_index: int) -> tuple[dict, dict, dict]:
    if sha256(PREREG) != LOCKED_SHA:
        raise RuntimeError("multi-scene port-location preregistration changed after lock")
    pre = json.loads(PREREG.read_text())
    model = pre["models"][model_name]
    if not (0 <= scene_index < len(model["scenes"])):
        raise IndexError(scene_index)
    return pre, model, model["scenes"][scene_index]


def native_zero(d: dict) -> bool:
    return all(float(v) == 0.0 for v in d.values())


def run_depthsplat(pre: dict, cfg: dict, scene_row: dict, scene_index: int, device: torch.device) -> dict:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments"))
    import depthsplat_port_location_heldout as D

    chunk, scene = scene_row["chunk"], scene_row["scene"]
    examples = D.P.load_chunk_examples(chunk)
    if scene not in examples:
        raise RuntimeError(f"scene {scene} not in {chunk}")
    context = D.P.make_context(examples[scene], scene)
    ci = [int(x) for x in context["index"][0].tolist()]
    target = D.RGB.make_target(examples[scene], scene, ci)
    target_dev = D.H.todev(target, device)
    model = D.H.make_encoder(device)
    base_contracts, literals = D.depthsplat_contracts(model)

    def infer(batch_cpu):
        with torch.inference_mode():
            return model(D.H.todev(batch_cpu, device), global_step=0, deterministic=True, scene_names=[scene])

    ref = infer(context)
    with torch.inference_mode():
        ref_rgb = D.Q.render_gaussians(ref["gaussians"], target_dev, render_chunk=3)
    infer_backend = D.A.load_backend("depthsplat")[2]
    scales = [float(x) for x in pre["unit_scales"]]
    threshold = float(cfg["boundary"]["rendered_rgb_mae_lt"])
    candidates, certs = {}, {}

    for cand in cfg["candidates"]:
        label = cand["label"]
        start, stop = map(int, cand["input_slice"])
        contracts = D.candidate_contracts(base_contracts, start, stop)
        plan = D.synthesize_plan(contracts, literals, source=f"DepthSplat port-location replication {scene_index}:{label}")
        state = {"a": 1.0}
        installed = D.install_repair(model, plan, lambda: state["a"])
        tracer = D.ContractPortTracer(model, contracts).install()
        try:
            tref, obs, order, endpoints, ratios = D.A.capture_suite(
                model, tracer, D.H, infer_backend, context, scene, device, scales, state=state
            )
            rows = D.fit_contract_ports(endpoints, order, tref, obs)
            reaudit = D.A.summarize(rows, 0.05)
            state["a"] = 1.0
            native = infer(context)
            with torch.inference_mode():
                native_rgb = D.Q.render_gaussians(native["gaussians"], target_dev, render_chunk=3)
            native_id = {
                "depth_max_abs": D.max_abs(native["depths"], ref["depths"]),
                "means_max_abs": D.max_abs(native["gaussians"].means, ref["gaussians"].means),
                "covariances_max_abs": D.max_abs(native["gaussians"].covariances, ref["gaussians"].covariances),
                "opacities_max_abs": D.max_abs(native["gaussians"].opacities, ref["gaussians"].opacities),
                "rgb_max_abs": D.max_abs(native_rgb, ref_rgb),
            }
            boundary = {}
            ref_span = D.A.inverse_span(context)
            for s in scales:
                sc = D.H.transform(context, s)
                st = D.H.transform(target, s)
                state["a"] = D.A.inverse_span(sc) / ref_span
                pred = infer(sc)
                with torch.inference_mode():
                    rgb = D.Q.render_gaussians(pred["gaussians"], D.H.todev(st, device), render_chunk=3)
                boundary[str(s)] = {
                    "rgb_mae": D.rgb_mae(rgb, ref_rgb),
                    "depth_rel_l2_after_undo": D.rel_l2(pred["depths"] / s, ref["depths"]),
                    "means_rel_l2_after_undo": D.rel_l2(pred["gaussians"].means / s, ref["gaussians"].means),
                    "cov_rel_l2_after_undo": D.rel_l2(pred["gaussians"].covariances / (s * s), ref["gaussians"].covariances),
                }
        finally:
            tracer.close(); installed.close()
        max_rgb = max(v["rgb_mae"] for v in boundary.values())
        cert = D.certify_repair_candidate(
            native_identity=native_zero(native_id),
            typed_closure=reaudit["failed_typed_ports"] == 0,
            boundary_checks=(D.BoundaryLawCheck("rendered_RGB_L0", max_rgb < threshold, max_rgb, threshold),),
        )
        certs[label] = cert
        candidates[label] = {
            "input_slice": [start, stop], "native_identity": native_id, "typed_reaudit": reaudit,
            "unit_ratios": ratios, "boundary": boundary, "certificate": cert.to_dict(),
        }
        print(json.dumps({"model":"depthsplat","scene_index":scene_index,"candidate":label,"accepted":cert.accepted,"max_rgb":max_rgb,"native_exact":native_zero(native_id),"typed_closure":reaudit["failed_typed_ports"]==0}, sort_keys=True), flush=True)

    selection = D.select_unique_hypothesis(certs)
    return {"context_indices":ci,"target_indices":[int(x) for x in target["index"][0].tolist()],"selection":selection.to_dict(),"candidates":candidates}


def run_mvsplat(pre: dict, cfg: dict, scene_row: dict, scene_index: int, device: torch.device) -> dict:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments"))
    import mvsplat_port_location_heldout as M

    chunk, scene = scene_row["chunk"], scene_row["scene"]
    examples = M.R.load_chunk_examples(chunk)
    if scene not in examples:
        raise RuntimeError(f"scene {scene} not in {chunk}")
    context = M.R.make_context(examples[scene], scene)
    ci = [int(x) for x in context["index"][0].tolist()]
    target = M.R.make_target(examples[scene], scene, ci)
    model = M.H.make_encoder(device, 2)
    base_contracts, literals = M.mvsplat_contracts(model)

    def infer(batch_cpu):
        dump = {}
        with torch.inference_mode():
            g = model(M.R.to_device(batch_cpu, device), global_step=300000, deterministic=True, visualization_dump=dump, scene_names=[scene])
        return g, dump["depth"]

    ref_g, ref_depth = infer(context)
    with torch.inference_mode():
        ref_rgb = M.MR.render_all(ref_g, target, device, render_chunk=3)
    infer_backend = M.A.load_backend("mvsplat")[2]
    scales = [float(x) for x in pre["unit_scales"]]
    b = cfg["boundary"]
    candidates, certs = {}, {}

    for cand in cfg["candidates"]:
        label = cand["label"]
        start, stop = map(int, cand["input_slice"])
        contracts = M.candidate_contracts(base_contracts, start, stop)
        plan = M.synthesize_plan(contracts, literals, source=f"MVSplat port-location replication {scene_index}:{label}")
        state = {"a": 1.0}
        installed = M.install_repair(model, plan, lambda: state["a"])
        tracer = M.ContractPortTracer(model, contracts).install()
        try:
            tref, obs, order, endpoints, ratios = M.A.capture_suite(
                model, tracer, M.H, infer_backend, context, scene, device, scales, state=state
            )
            rows = M.fit_contract_ports(endpoints, order, tref, obs)
            reaudit = M.A.summarize(rows, 0.05)
            state["a"] = 1.0
            ng, nd = infer(context)
            with torch.inference_mode(): nrgb = M.MR.render_all(ng, target, device, render_chunk=3)
            native_id = {
                "depth_max_abs": M.max_abs(nd, ref_depth), "means_max_abs": M.max_abs(ng.means, ref_g.means),
                "covariances_max_abs": M.max_abs(ng.covariances, ref_g.covariances), "opacities_max_abs": M.max_abs(ng.opacities, ref_g.opacities),
                "rgb_max_abs": M.max_abs(nrgb, ref_rgb),
            }
            boundary = {}
            for s in scales:
                sc, st = M.R.transform(context, s), M.R.transform(target, s)
                state["a"] = M.A.inverse_span(sc) / M.A.inverse_span(context)
                g, depth = infer(sc)
                with torch.inference_mode(): rgb = M.MR.render_all(g, st, device, render_chunk=3)
                boundary[str(s)] = {
                    "rgb_mae": M.rgb_mae(rgb, ref_rgb), "depth_rel_l2_after_undo": M.rel_l2(depth / s, ref_depth),
                    "means_rel_l2_after_undo": M.rel_l2(g.means / s, ref_g.means), "cov_rel_l2_after_undo": M.rel_l2(g.covariances / (s * s), ref_g.covariances),
                }
        finally:
            tracer.close(); installed.close()
        mx = {k:max(v[k] for v in boundary.values()) for k in ("rgb_mae","depth_rel_l2_after_undo","means_rel_l2_after_undo","cov_rel_l2_after_undo")}
        cert = M.certify_repair_candidate(
            native_identity=native_zero(native_id), typed_closure=reaudit["failed_typed_ports"] == 0,
            boundary_checks=(
                M.BoundaryLawCheck("rendered_RGB_L0", mx["rgb_mae"] < float(b["rendered_rgb_mae_lt"]), mx["rgb_mae"], float(b["rendered_rgb_mae_lt"])),
                M.BoundaryLawCheck("depth_L1", mx["depth_rel_l2_after_undo"] < float(b["depth_rel_l2_after_undo_lt"]), mx["depth_rel_l2_after_undo"], float(b["depth_rel_l2_after_undo_lt"])),
                M.BoundaryLawCheck("Gaussian_means_L1", mx["means_rel_l2_after_undo"] < float(b["means_rel_l2_after_undo_lt"]), mx["means_rel_l2_after_undo"], float(b["means_rel_l2_after_undo_lt"])),
                M.BoundaryLawCheck("Gaussian_covariance_L2", mx["cov_rel_l2_after_undo"] < float(b["covariance_rel_l2_after_undo_lt"]), mx["cov_rel_l2_after_undo"], float(b["covariance_rel_l2_after_undo_lt"])),
            ),
        )
        certs[label] = cert
        candidates[label] = {"input_slice":[start,stop],"native_identity":native_id,"typed_reaudit":reaudit,"unit_ratios":ratios,"boundary":boundary,"certificate":cert.to_dict()}
        print(json.dumps({"model":"mvsplat","scene_index":scene_index,"candidate":label,"accepted":cert.accepted,"maxima":mx,"native_exact":native_zero(native_id),"typed_closure":reaudit["failed_typed_ports"]==0}, sort_keys=True), flush=True)

    selection = M.select_unique_hypothesis(certs)
    return {"context_indices":ci,"target_indices":[int(x) for x in target["index"][0].tolist()],"selection":selection.to_dict(),"candidates":candidates}


def run_f4splat(pre: dict, cfg: dict, scene_row: dict, scene_index: int, device: torch.device) -> dict:
    sys.path.insert(0, str(ROOT / "experiments"))
    import f4splat_port_hypothesis_heldout as F
    import f4splat_contract_robustness as R
    import f4splat_21scene_unit_gcg as H21

    chunk, scene = scene_row["chunk"], scene_row["scene"]
    examples = H21.load_examples(chunk)
    if scene not in examples:
        raise RuntimeError(f"scene {scene} not in {chunk}")
    images_cpu, ci = H21.context_images(examples[scene], scene)
    model = R.A.F4SplatHubModel.from_pretrained(str(R.A.H.MODEL_DIR), token=None).eval().to(device)
    images = images_cpu.to(device)
    with torch.inference_mode(): encoded = model.encode_context(images, frames_chunk_size=8)
    contracts, literals = R.A._rcontracts.f4splat_contracts(model)
    if literals: raise RuntimeError("unexpected F4Splat literal contracts")
    scale_contract = next(c for c in contracts if c.repair_group == "f4splat_gaussian_size")
    base_rule = scale_contract.output_paths[0]
    with torch.inference_mode():
        reference_scene = model.gaussians_from_encoded(encoded, budget_ratio=0.25)
        target0, intr0 = model.make_trajectory(reference_scene, num_frames=12, trajectory="interpolate")
        reference_render = R.A.H.render(model, reference_scene, target0, intr0, unit_scale=1.0)
    candidates, certs = {}, {}
    scales = [float(x) for x in pre["unit_scales"]]
    for cand in cfg["candidates"]:
        label = cand["label"]
        path = tuple(cand["output_path"])
        contract = replace(scale_contract, name=f"F4Splat replication L1 candidate {label}", output_paths=(replace(base_rule, path=path, label=f"L1 candidate:{label}"),))
        result = R.run_variant(model, encoded, reference_scene, reference_render, (contract,), scales, 0.25)
        cert = F.restore_certificate(result["certificate"])
        certs[label] = cert; candidates[label] = result
        print(json.dumps({"model":"f4splat","scene_index":scene_index,"candidate":label,"accepted":cert.accepted,"rgb_mae":result["boundary"]["rgb_mae"],"native_exact":all(float(v)==0 for v in result["native_identity_max_abs"].values()),"typed_closure":result["repaired"]["failed_typed_ports"]==0}, sort_keys=True), flush=True)
    selection = R._rv.select_unique_hypothesis(certs)
    return {"context_indices":ci,"selection":selection.to_dict(),"candidates":candidates}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthsplat","mvsplat","f4splat"], required=True)
    ap.add_argument("--scene-index", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    pre, cfg, scene_row = load_protocol(args.model, args.scene_index)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    device = torch.device(args.device); torch.cuda.set_device(device); torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    result = {"depthsplat":run_depthsplat,"mvsplat":run_mvsplat,"f4splat":run_f4splat}[args.model](pre,cfg,scene_row,args.scene_index,device)
    expected = cfg["expected_unique_candidate"]
    recovered = result["selection"]["unique"] and result["selection"]["selected_label"] == expected
    payload = {
        "metadata":{"preregistration":str(PREREG.relative_to(ROOT)),"preregistration_sha256":sha256(PREREG),"model":args.model,"scene_index":args.scene_index,"chunk":scene_row["chunk"],"scene":scene_row["scene"],"scales":pre["unit_scales"],"fixed_semantic_exponent":cfg["fixed_semantic_exponent"],"claim_boundary":pre["claim_boundary"]},
        **result,
        "expected_unique_candidate":expected,
        "recovered_expected_port":recovered,
    }
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    out=OUT_DIR/f"{args.model}_scene{args.scene_index}.json"; out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps({"result":str(out),"selection":result["selection"],"recovered_expected_port":recovered},indent=2),flush=True)
    if not recovered: raise SystemExit(1)


if __name__ == "__main__": main()

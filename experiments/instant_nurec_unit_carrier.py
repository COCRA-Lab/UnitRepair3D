#!/usr/bin/env python3
"""Released-checkpoint passive-unit test for Instant-NuRec's scene_rescale carrier.

Protocols: ``experiments/instant_nurec_unit_carrier_prereg.json`` and the
stricter compiler-facing ``instant_nurec_explicit_carrier_prereg.json``.

The PA-front checkpoint is evaluated on 18 deterministic frames from the already
frozen DL3DV manifest.  DL3DV is intentionally OOD here: this is a physical
metamorphic correctness test, never a standard Instant-NuRec quality claim.

Two actions are compared for each passive world-unit scale ``s``:

* raw/fixed carrier: physical C2W translations and ray origins scale by ``s``
  while the released ``scene_rescale=r`` is held fixed;
* compiled typed carrier: the same physical action while UnitRepair derives
  ``scene_rescale -> r/s`` from a declarative ``L^-1`` scalar contract.

No checkpoint weight is changed. The compiler mutates the scalar only for the
duration of the wrapped call and restores its released value afterwards. This
tests whether the architecture already exposes a coherent inverse-length
checkpoint-unit carrier and whether the generic compiler can drive it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "instant_nurec_unit_carrier_prereg.json"
EXPLICIT_PREREG = ROOT / "experiments" / "instant_nurec_explicit_carrier_prereg.json"
AMENDMENT = ROOT / "experiments" / "instant_nurec_carrier_prereg_amendment.json"
CONTRACT_SPEC = ROOT / "specs" / "instant_nurec.json"
OUT = ROOT / "results" / "instant_nurec_unit_carrier.json"
UP = ROOT / "third_party" / "instant_nurec"
DATA = ROOT / "external_data" / "depthsplat" / "dl3dv_480p_test_large" / "test"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_image(raw: torch.Tensor) -> torch.Tensor:
    image = Image.open(BytesIO(raw.numpy().tobytes())).convert("RGB")
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def resize_crop_one(image: torch.Tensor, target_hw: tuple[int, int]) -> tuple[torch.Tensor, int, int]:
    """DepthSplat-style cover-resize + centered crop, allowing upscale."""
    _, h_in, w_in = image.shape
    h_out, w_out = target_hw
    factor = max(h_out / h_in, w_out / w_in)
    h_scaled = round(h_in * factor)
    w_scaled = round(w_in * factor)

    arr = (image.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    pil = Image.fromarray(arr).resize((w_scaled, h_scaled), Image.Resampling.LANCZOS)
    scaled = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    row = (h_scaled - h_out) // 2
    col = (w_scaled - w_out) // 2
    return scaled[:, row : row + h_out, col : col + w_out], h_scaled, w_scaled


def convert_cameras(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = raw.shape[0]
    K = torch.eye(3, dtype=torch.float32).repeat(n, 1, 1)
    fx, fy, cx, cy = raw[:, :4].float().T
    K[:, 0, 0] = fx
    K[:, 1, 1] = fy
    K[:, 0, 2] = cx
    K[:, 1, 2] = cy
    w2c = torch.eye(4, dtype=torch.float32).repeat(n, 1, 1)
    w2c[:, :3] = raw[:, 6:].reshape(n, 3, 4).float()
    return torch.linalg.inv(w2c), K


def load_inputs(pre: dict) -> dict[str, torch.Tensor | str | list[int]]:
    proto = pre["ood_input_protocol"]
    payload = torch.load(DATA / proto["chunk"], map_location="cpu", weights_only=False)
    example = next(x for x in payload if x.get("key") == proto["scene"])
    inds = [int(i) for i in proto["frame_indices"]]
    if len(example["images"]) != int(proto["source_frame_count"]):
        raise RuntimeError("source frame count changed after preregistration")

    c2w_all, K_all = convert_cameras(example["cameras"])
    images = [decode_image(example["images"][i]) for i in inds]
    target = (int(pre["upstream"]["native_height"]), int(pre["upstream"]["native_width"]))

    processed = []
    scaled_shapes = []
    for image in images:
        out, hs, ws = resize_crop_one(image, target)
        processed.append(out)
        scaled_shapes.append((hs, ws))
    if len(set(scaled_shapes)) != 1:
        raise RuntimeError(f"source image shapes are inconsistent: {scaled_shapes}")
    hs, ws = scaled_shapes[0]

    K = K_all[inds].clone()
    # Match the normalized-intrinsics update in DepthSplat's centered crop shim.
    K[:, 0, 0] *= ws / target[1]
    K[:, 1, 1] *= hs / target[0]
    c2w = c2w_all[inds].contiguous()
    rgb = torch.stack(processed).permute(0, 2, 3, 1).contiguous()  # V,H,W,3

    return {
        "scene": proto["scene"],
        "indices": inds,
        "rgb": rgb,
        "c2w": c2w,
        "K": K,
    }


def build_rays(c2w: torch.Tensor, K: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """World-space pinhole unit rays and z-depth/distance conversion factor."""
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) / float(h)
    xs = (torch.arange(w, dtype=torch.float32) + 0.5) / float(w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pixel = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)  # H,W,3 normalized image coords

    dirs_world = []
    depth_scales = []
    origins = []
    for v in range(c2w.shape[0]):
        invK = torch.linalg.inv(K[v])
        dcam = pixel @ invK.T
        dcam = torch.nn.functional.normalize(dcam, dim=-1)
        depth_scales.append(dcam[..., 2:3])
        R = c2w[v, :3, :3]
        dworld = dcam @ R.T
        dworld = torch.nn.functional.normalize(dworld, dim=-1)
        dirs_world.append(dworld)
        origins.append(c2w[v, :3, 3].view(1, 1, 3).expand(h, w, 3))

    dirs = torch.stack(dirs_world, dim=0)
    origins_t = torch.stack(origins, dim=0)
    rays = torch.cat((origins_t, dirs), dim=-1)
    d2z = torch.stack(depth_scales, dim=0)
    return rays, d2z


def make_fov(K: torch.Tensor) -> torch.Tensor:
    fx = K[:, 0, 0]
    fy = K[:, 1, 1]
    fov_w = 2.0 * torch.atan(0.5 / fx)
    fov_h = 2.0 * torch.atan(0.5 / fy)
    return torch.stack((fov_w, fov_h), dim=-1)


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    num = torch.linalg.vector_norm((af - bf).reshape(-1))
    den = torch.linalg.vector_norm(bf.reshape(-1)).clamp_min(1e-12)
    return float((num / den).item())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def unpack_dense(output):
    if not isinstance(output, tuple) or len(output) != 8:
        raise TypeError(f"PA-front expected dense 8-tuple, got {type(output)!r}")
    names = ("positions", "rotations", "scales", "opacities", "rgb", "semantic_class", "normals", "affine")
    return dict(zip(names, output, strict=True))


def metric_row(candidate: dict[str, torch.Tensor], reference: dict[str, torch.Tensor], scale: float) -> dict:
    row = {
        "positions_rel_l2_after_undo": rel_l2(candidate["positions"] / scale, reference["positions"]),
        "scales_rel_l2_after_undo": rel_l2(candidate["scales"] / scale, reference["scales"]),
        "rotation_rel_l2": rel_l2(candidate["rotations"], reference["rotations"]),
        "opacity_rel_l2": rel_l2(candidate["opacities"], reference["opacities"]),
        "rgb_rel_l2": rel_l2(candidate["rgb"], reference["rgb"]),
        "normal_rel_l2": rel_l2(candidate["normals"], reference["normals"]),
        "affine_rel_l2": rel_l2(candidate["affine"], reference["affine"]),
        "semantic_exact_fraction": float((candidate["semantic_class"] == reference["semantic_class"]).float().mean().item()),
        "positions_max_abs_after_undo": max_abs(candidate["positions"] / scale, reference["positions"]),
        "scales_max_abs_after_undo": max_abs(candidate["scales"] / scale, reference["scales"]),
        "rotation_max_abs": max_abs(candidate["rotations"], reference["rotations"]),
        "opacity_max_abs": max_abs(candidate["opacities"], reference["opacities"]),
        "rgb_max_abs": max_abs(candidate["rgb"], reference["rgb"]),
        "normal_max_abs": max_abs(candidate["normals"], reference["normals"]),
        "affine_max_abs": max_abs(candidate["affine"], reference["affine"]),
    }
    return row


def native_identity(candidate: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> dict:
    details = {}
    exact = True
    for name in reference:
        a, b = candidate[name], reference[name]
        if a.dtype.is_floating_point:
            diff = max_abs(a, b)
            same = bool(torch.equal(a, b))
            details[name] = {"torch_equal": same, "max_abs": diff}
        else:
            same = bool(torch.equal(a, b))
            details[name] = {"torch_equal": same}
        exact = exact and same
    return {"exact": exact, "fields": details}


class InstantNuRecTensorAdapter(torch.nn.Module):
    """Thin released-input adapter exposing one scalar checkpoint-unit carrier.

    Upstream multiplies physical camera translation by ``scene_rescale`` before
    CameraEncoder and divides predicted depth/Gaussian scale by the same scalar.
    The direct static-core runner receives already extracted tensors, so this
    adapter reproduces that preprocessing and scopes the core scalar to the same
    value. UnitRepair wraps this module's ``scene_rescale`` attribute.
    """

    def __init__(self, core: torch.nn.Module, scene_rescale: float):
        super().__init__()
        self.core = core
        self.scene_rescale = float(scene_rescale)

    def forward(self, rgb, c2w_physical, fov, rays, distance_to_depth_scale, camera_idxs):
        c2w = c2w_physical.clone()
        c2w[..., :3, 3] *= self.scene_rescale
        prior = self.core.scene_rescale
        self.core.scene_rescale = self.scene_rescale
        try:
            return self.core(rgb, c2w, fov, rays, distance_to_depth_scale, camera_idxs)
        finally:
            self.core.scene_rescale = prior


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    pre = json.loads(PREREG.read_text())
    explicit = json.loads(EXPLICIT_PREREG.read_text())
    amendment = json.loads(AMENDMENT.read_text())
    if sha256(PREREG) != "cd9e7c79dfaec94b4e7889b9cb42bfbc02f675a85804ff66364bc04eb2fe60b9":
        raise RuntimeError("unit-carrier preregistration changed after lock")
    if sha256(EXPLICIT_PREREG) != "916d31cc9b7c0be0da639279a1b004f7862077d5b6f546aeab0a41749a6b1043":
        raise RuntimeError("explicit-carrier preregistration changed after lock")
    if sha256(AMENDMENT) != "a498de52c8a75de07295122206f922c72ada07ee33542a826f6a29bb62bfe32a":
        raise RuntimeError("pre-forward carrier amendment changed after lock")
    if [x["sha256"] for x in amendment["parent_protocols"]] != [sha256(PREREG), sha256(EXPLICIT_PREREG)]:
        raise RuntimeError("carrier amendment does not reference the frozen parent protocols")
    checkpoint = ROOT / pre["upstream"]["checkpoint"]
    if checkpoint.stat().st_size != int(pre["upstream"]["checkpoint_bytes"]):
        raise RuntimeError("checkpoint byte count differs from preregistration")
    if sha256(checkpoint) != pre["upstream"]["checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash differs from preregistration")
    if explicit["model"]["checkpoint_sha256"] != pre["upstream"]["checkpoint_sha256"]:
        raise RuntimeError("the two frozen protocols disagree on checkpoint identity")
    if explicit["data"]["scene"] != pre["ood_input_protocol"]["scene"]:
        raise RuntimeError("the two frozen protocols disagree on scene identity")
    if [float(x) for x in explicit["unit_action"]["unit_scales"]] != [float(x) for x in pre["unit_scales"]]:
        raise RuntimeError("the two frozen protocols disagree on unit scales")

    from src.contract_spec import compile_contract_spec  # noqa: E402
    from src.unit_repair import install_repair, synthesize_plan  # noqa: E402

    sys.path.insert(0, str(UP))
    from instant_nurec.config_schema.models import KelvinDPTDecoderConfig, KelvinModelConfig  # noqa: E402
    from instant_nurec.model.static_core import KelvinStaticCore  # noqa: E402

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    data = load_inputs(pre)
    rgb_cpu = data["rgb"]
    c2w_phys_cpu = data["c2w"]
    K_cpu = data["K"]
    assert isinstance(rgb_cpu, torch.Tensor) and isinstance(c2w_phys_cpu, torch.Tensor) and isinstance(K_cpu, torch.Tensor)
    V, H, W, _ = rgb_cpu.shape
    if (V, H, W) != (
        int(pre["upstream"]["native_frames"]),
        int(pre["upstream"]["native_height"]),
        int(pre["upstream"]["native_width"]),
    ):
        raise RuntimeError(f"native input shape mismatch: {(V, H, W)}")

    rays_ref_cpu, d2z_cpu = build_rays(c2w_phys_cpu, K_cpu, H, W)
    fov_cpu = make_fov(K_cpu)
    dirs_cpu = rays_ref_cpu[..., 3:].contiguous()
    origins_ref_cpu = rays_ref_cpu[..., :3].contiguous()

    rgb = rgb_cpu.unsqueeze(0).to(device)
    dirs = dirs_cpu.unsqueeze(0).to(device)
    origins_ref = origins_ref_cpu.unsqueeze(0).to(device)
    d2z = d2z_cpu.unsqueeze(0).to(device)
    fov = fov_cpu.unsqueeze(0).to(device)
    c2w_phys = c2w_phys_cpu.unsqueeze(0).to(device)
    camera_idxs = torch.full((1, V), int(pre["ood_input_protocol"]["camera_index"]), dtype=torch.int64, device=device)

    cfg = KelvinModelConfig(decoder=KelvinDPTDecoderConfig(motion_depth=1))
    base_r = float(pre["upstream"]["native_scene_rescale"])
    if abs(float(cfg.scene_rescale) - base_r) > 1e-12:
        raise RuntimeError(f"source default scene_rescale changed: {cfg.scene_rescale}")
    core = KelvinStaticCore(cfg).eval()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    incompatible = core.load_state_dict(state_dict, strict=True)
    del state_dict
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict checkpoint load mismatch: {incompatible}")
    adapter = InstantNuRecTensorAdapter(core.to(device), base_r).eval()

    compiled = compile_contract_spec(CONTRACT_SPEC)
    plan = synthesize_plan(
        compiled.module_contracts,
        compiled.literal_contracts,
        scalar_attribute_contracts=compiled.scalar_attribute_contracts,
        source="Instant-NuRec declarative L^-1 checkpoint-unit carrier",
    )
    if plan.conversion_count != 1 or len(plan.scalar_attribute_contracts) != 1:
        raise RuntimeError(f"unexpected explicit-carrier plan: {plan}")
    if plan.scalar_attribute_contracts[0].exponent != -1:
        raise RuntimeError("Instant-NuRec carrier must derive L^-1")

    def run(scale: float) -> tuple[dict[str, torch.Tensor], float]:
        c2w = c2w_phys.clone()
        c2w[..., :3, 3] *= scale
        origins = origins_ref * scale
        rays = torch.cat((origins, dirs), dim=-1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = unpack_dense(adapter(rgb, c2w, fov, rays, d2z, camera_idxs))
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        return out, elapsed

    scales = [float(x) for x in pre["unit_scales"]]
    reference, ref_time = run(1.0)
    raw = {}
    for s in scales:
        got, elapsed = run(s)
        row = metric_row(got, reference, s)
        row["elapsed_s"] = elapsed
        row["effective_scene_rescale"] = base_r
        raw[str(s)] = row
        del got
        torch.cuda.empty_cache()
        print(json.dumps({"event": "raw_scale_done", "scale": s, "metrics": row}, sort_keys=True), flush=True)

    inverse_state = {"a": 1.0}
    installed = install_repair(adapter, plan, lambda: inverse_state["a"])
    try:
        native, native_time = run(1.0)
        identity = native_identity(native, reference)
        del native
        if adapter.scene_rescale != base_r or adapter.core.scene_rescale != base_r:
            raise RuntimeError("carrier value was not restored after native compiled call")

        carrier = {}
        for s in scales:
            inverse_state["a"] = 1.0 / s
            got, elapsed = run(s)
            row = metric_row(got, reference, s)
            row["elapsed_s"] = elapsed
            row["effective_scene_rescale"] = base_r / s
            row["postcall_adapter_scene_rescale"] = float(adapter.scene_rescale)
            row["postcall_core_scene_rescale"] = float(adapter.core.scene_rescale)
            carrier[str(s)] = row
            del got
            torch.cuda.empty_cache()
            print(json.dumps({"event": "compiled_carrier_scale_done", "scale": s, "metrics": row}, sort_keys=True), flush=True)
    finally:
        installed.close()
    if adapter.scene_rescale != base_r or adapter.core.scene_rescale != base_r:
        raise RuntimeError("carrier value was not restored after compiler uninstall")

    strict = explicit["acceptance"]
    loose = pre["primary_acceptance"]
    per_scale_pass = {}
    for key, row in carrier.items():
        per_scale_pass[key] = (
            row["positions_rel_l2_after_undo"] <= float(strict["carrier_positions_rel_l2_after_undo_max"])
            and row["scales_rel_l2_after_undo"] <= float(strict["carrier_scales_rel_l2_after_undo_max"])
            and row["rotation_max_abs"] <= float(strict["carrier_rotation_max_abs"])
            and row["rgb_max_abs"] <= float(strict["carrier_rgb_max_abs"])
            and row["opacity_max_abs"] <= float(strict["carrier_opacity_max_abs"])
            and row["normal_rel_l2"] < float(loose["carrier_dimensionless_rel_l2_lt"])
            and row["affine_rel_l2"] < float(loose["carrier_dimensionless_rel_l2_lt"])
            and row["semantic_exact_fraction"] >= float(loose["carrier_semantic_exact_fraction"])
            and row["postcall_adapter_scene_rescale"] == base_r
            and row["postcall_core_scene_rescale"] == base_r
        )

    result = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": sha256(PREREG),
            "explicit_carrier_preregistration": str(EXPLICIT_PREREG.relative_to(ROOT)),
            "explicit_carrier_preregistration_sha256": sha256(EXPLICIT_PREREG),
            "pre_forward_amendment": str(AMENDMENT.relative_to(ROOT)),
            "pre_forward_amendment_sha256": sha256(AMENDMENT),
            "resolved_preprocessing": amendment["resolved_preprocessing"],
            "contract_spec": str(CONTRACT_SPEC.relative_to(ROOT)),
            "contract_spec_sha256": sha256(CONTRACT_SPEC),
            "upstream_commit": pre["upstream"]["git_commit"],
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": sha256(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "model": "Instant-NuRec released PA-front",
            "dataset_role": "OOD passive-unit correctness probe on frozen DL3DV scene; not reconstruction quality",
            "scene": data["scene"],
            "frame_indices": data["indices"],
            "input_shape": [1, V, H, W, 3],
            "native_scene_rescale": base_r,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(device),
        },
        "strict_checkpoint_load": True,
        "compiler": {
            "derived_exponents": dict(compiled.derived_exponents),
            "conversion_count": plan.conversion_count,
            "scalar_attribute_contracts": [
                {
                    "name": c.name,
                    "module_path": c.module_path,
                    "attribute": c.attribute,
                    "exponent": c.exponent,
                    "repair_group": c.repair_group,
                }
                for c in plan.scalar_attribute_contracts
            ],
            "identity_certificate": plan.identity_certificate(),
        },
        "reference_elapsed_s": ref_time,
        "native_compiled_elapsed_s": native_time,
        "native_identity": identity,
        "raw_fixed_carrier": raw,
        "compiled_typed_carrier": carrier,
        "compiled_typed_carrier_scale_pass": per_scale_pass,
        "all_pass": identity["exact"] and all(per_scale_pass.values()),
        "claim_boundary": pre["claim_boundary"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "result": str(OUT),
        "all_pass": result["all_pass"],
        "native_identity_exact": identity["exact"],
        "compiled_typed_carrier_scale_pass": per_scale_pass,
    }, indent=2), flush=True)
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

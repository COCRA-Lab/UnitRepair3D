#!/usr/bin/env python3
"""Real-checkpoint equivalence of UnitRepair's scalar carrier compiler.

Parent physical protocol: ``instant_nurec_unit_carrier_prereg.json``.
This script does not replace or reinterpret that experiment.  It independently
checks that the generic declarative ``ScalarAttributeContract`` produces exactly
the same frozen-core tensors as the parent's manual ``scene_rescale=r/s`` action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import instant_nurec_unit_carrier as P  # noqa: E402
from src.contract_spec import compile_contract_spec  # noqa: E402
from src.unit_repair import install_repair, synthesize_plan  # noqa: E402

PREREG = ROOT / "experiments" / "instant_nurec_compiler_equivalence_prereg.json"
PARENT = ROOT / "experiments" / "instant_nurec_unit_carrier_prereg.json"
SPEC = ROOT / "specs" / "instant_nurec.json"
OUT = ROOT / "results" / "instant_nurec_compiler_equivalence.json"
UP = ROOT / "third_party" / "instant_nurec"
LOCKED_PREREG_SHA256 = "0ecd96c9b787845e26dce66c5859a935cfb7fe06d889ef2e0064a444e65bb703"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def field_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict:
    rows = {}
    all_equal = True
    for name in a:
        if name not in b:
            raise KeyError(f"missing output field {name!r}")
        same = bool(torch.equal(a[name], b[name]))
        row = {"torch_equal": same, "shape": list(a[name].shape), "dtype": str(a[name].dtype)}
        if a[name].dtype.is_floating_point:
            row["max_abs"] = P.max_abs(a[name], b[name])
        rows[name] = row
        all_equal = all_equal and same
    return {"all_equal": all_equal, "fields": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    pre = json.loads(PREREG.read_text())
    parent = json.loads(PARENT.read_text())
    if sha256(PREREG) != LOCKED_PREREG_SHA256:
        raise RuntimeError("compiler preregistration changed after lock")
    if sha256(PARENT) != pre["parent_protocol_sha256"]:
        raise RuntimeError("parent preregistration changed after compiler lock")
    if sha256(SPEC) != pre["contract_spec_sha256"]:
        raise RuntimeError("Instant-NuRec contract spec changed after compiler lock")

    checkpoint = ROOT / parent["upstream"]["checkpoint"]
    if sha256(checkpoint) != parent["upstream"]["checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash differs from parent protocol")

    sys.path.insert(0, str(UP))
    from instant_nurec.config_schema.models import KelvinDPTDecoderConfig, KelvinModelConfig  # noqa: E402
    from instant_nurec.model.static_core import KelvinStaticCore  # noqa: E402

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    data = P.load_inputs(parent)
    rgb_cpu = data["rgb"]
    c2w_phys_cpu = data["c2w"]
    K_cpu = data["K"]
    assert isinstance(rgb_cpu, torch.Tensor)
    assert isinstance(c2w_phys_cpu, torch.Tensor)
    assert isinstance(K_cpu, torch.Tensor)
    V, H, W, _ = rgb_cpu.shape
    rays_ref_cpu, d2z_cpu = P.build_rays(c2w_phys_cpu, K_cpu, H, W)
    fov_cpu = P.make_fov(K_cpu)

    rgb = rgb_cpu.unsqueeze(0).to(device)
    dirs = rays_ref_cpu[..., 3:].contiguous().unsqueeze(0).to(device)
    origins_ref = rays_ref_cpu[..., :3].contiguous().unsqueeze(0).to(device)
    d2z = d2z_cpu.unsqueeze(0).to(device)
    fov = fov_cpu.unsqueeze(0).to(device)
    c2w_phys = c2w_phys_cpu.unsqueeze(0).to(device)
    camera_idxs = torch.full(
        (1, V),
        int(parent["ood_input_protocol"]["camera_index"]),
        dtype=torch.int64,
        device=device,
    )

    cfg = KelvinModelConfig(decoder=KelvinDPTDecoderConfig(motion_depth=1))
    base_r = float(parent["upstream"]["native_scene_rescale"])
    if abs(float(cfg.scene_rescale) - base_r) > 1e-12:
        raise RuntimeError(f"source default scene_rescale changed: {cfg.scene_rescale}")
    core = KelvinStaticCore(cfg).eval()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    incompatible = core.load_state_dict(state_dict, strict=True)
    del state_dict
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict checkpoint load mismatch: {incompatible}")
    core = core.to(device)

    def inputs_for(scale: float, current_r: float):
        c2w = c2w_phys.clone()
        c2w[..., :3, 3] *= float(scale)
        c2w[..., :3, 3] *= float(current_r)
        origins = origins_ref * float(scale)
        rays = torch.cat((origins, dirs), dim=-1)
        return c2w, rays

    def forward(current_r: float, scale: float):
        c2w, rays = inputs_for(scale, current_r)
        with torch.inference_mode():
            return P.unpack_dense(core(rgb, c2w, fov, rays, d2z, camera_idxs))

    # Native released reference before any compiler installation.
    core.scene_rescale = base_r
    reference = forward(base_r, 1.0)

    # Independently preregistered manual typed-carrier outputs.
    manual = {}
    for s in [float(x) for x in pre["unit_scales"]]:
        current_r = base_r / s
        core.scene_rescale = current_r
        manual[str(s)] = forward(current_r, s)
    core.scene_rescale = base_r

    compiled_spec = compile_contract_spec(SPEC)
    plan = synthesize_plan(
        compiled_spec.module_contracts,
        compiled_spec.literal_contracts,
        scalar_attribute_contracts=compiled_spec.scalar_attribute_contracts,
        source="Instant-NuRec declarative scalar-carrier equivalence",
    )
    if plan.conversion_count != int(pre["acceptance"]["repair_plan_conversion_count"]):
        raise RuntimeError(f"unexpected compiler conversion count {plan.conversion_count}")
    identity_certificate = plan.identity_certificate()
    state = {"a": 1.0}
    installed = install_repair(core, plan, lambda: state["a"])
    try:
        # At a=1, the compiler must be bitwise identical to the released core.
        native_compiled = forward(base_r, 1.0)
        native_identity = field_equal(native_compiled, reference)
        attribute_native_restored = core.scene_rescale == base_r

        rows = {}
        all_restored = attribute_native_restored
        all_equal = native_identity["all_equal"]
        for s in [float(x) for x in pre["unit_scales"]]:
            state["a"] = 1.0 / s
            current_r = base_r / s
            got = forward(current_r, s)
            eq = field_equal(got, manual[str(s)])
            restored = core.scene_rescale == base_r
            rows[str(s)] = {
                "current_scene_rescale": current_r,
                "manual_vs_compiler": eq,
                "attribute_restored_after_forward": restored,
            }
            all_equal = all_equal and eq["all_equal"]
            all_restored = all_restored and restored
            print(json.dumps({"event": "compiler_scale", "scale": s, "all_equal": eq["all_equal"], "restored": restored}), flush=True)
    finally:
        installed.close()
        core.scene_rescale = base_r

    result = {
        "metadata": {
            "preregistration": str(PREREG.relative_to(ROOT)),
            "preregistration_sha256": sha256(PREREG),
            "parent_protocol": str(PARENT.relative_to(ROOT)),
            "parent_protocol_sha256": sha256(PARENT),
            "contract_spec": str(SPEC.relative_to(ROOT)),
            "contract_spec_sha256": sha256(SPEC),
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": sha256(checkpoint),
            "scene": data["scene"],
            "frame_indices": data["indices"],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(device),
        },
        "strict_checkpoint_load": True,
        "repair_plan": {
            "conversion_count": plan.conversion_count,
            "identity_certificate": identity_certificate,
        },
        "native_compiler_identity": native_identity,
        "scale_rows": rows,
        "all_manual_vs_compiler_equal": all_equal,
        "all_attribute_restored": all_restored,
        "all_pass": (
            identity_certificate["exact_identity_by_construction"]
            and native_identity["all_equal"]
            and all_equal
            and all_restored
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "result": str(OUT),
        "all_pass": result["all_pass"],
        "native_identity": native_identity["all_equal"],
        "all_manual_vs_compiler_equal": all_equal,
        "all_attribute_restored": all_restored,
    }, indent=2), flush=True)
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

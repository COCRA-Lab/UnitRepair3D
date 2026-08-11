#!/usr/bin/env python3
"""Jointly synthesize an F4Splat output location and physical exponent.

The runner does not import UnitRepair reconstruction-contract specs or any prior
F4Splat semantic-hypothesis evaluator. Candidate attributes come from a
process-isolated runtime unit-orbit generator. The search then enumerates the
Cartesian product of those attributes and frozen integer exponents and accepts
only a unique hypothesis satisfying native identity, its own typed orbit, and
independent RGB/means physical boundary laws.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import subprocess
import sys
import tempfile
import types
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "f4splat_joint_contract_synthesis_protocol.json"
LOCKED_SHA = "c2595adc5423e16b648231fbee9b72e0b79700b57a779a795f69fa30a29b2471"
F4 = ROOT / "third_party" / "f4splat"
MODEL_DIR = F4 / "hub" / "f4splat" / "re10k-2view"
DATA = ROOT / "external_data" / "depthsplat" / "dl3dv_480p_test_large" / "test"
OUT = ROOT / "results" / "f4splat_joint_contract_synthesis.json"

# Load generic UnitRepair machinery under a private package alias before F4Splat
# claims the top-level package name `src`. No semantic reconstruction contracts
# are imported into this process.
_pkg = types.ModuleType("joint_unit_core")
_pkg.__path__ = [str(ROOT / "src")]
sys.modules[_pkg.__name__] = _pkg
_urepair = importlib.import_module("joint_unit_core.unit_repair")
_rv = importlib.import_module("joint_unit_core.repair_validation")
_ut = importlib.import_module("joint_unit_core.unit_trace")

sys.path.insert(0, str(F4))
from src.model.f4splat_hub import F4SplatEncodedContext, F4SplatHubModel  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(raw: torch.Tensor) -> torch.Tensor:
    return pil_to_tensor(Image.open(BytesIO(raw.numpy().tobytes())).convert("RGB")).float() / 255.0


def load_images(chunk: str, scene: str, indices: list[int]) -> torch.Tensor:
    payload = torch.load(DATA / chunk, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        payload = [payload]
    example = next((x for x in payload if x.get("key") == scene), None)
    if example is None:
        raise KeyError((chunk, scene))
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


def sample(t: torch.Tensor, n: int = 2048) -> torch.Tensor:
    x = t.detach().float().reshape(-1).cpu()
    if x.numel() <= n:
        return x
    return x[:: max(1, x.numel() // n)][:n]


def rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    n = torch.linalg.vector_norm((actual.float() - expected.float()).reshape(-1))
    d = torch.linalg.vector_norm(expected.float().reshape(-1)).clamp_min(1e-12)
    return float((n / d).item())


def max_abs(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).abs().max().item())


def render(model, scene, target_c2w, target_intrinsics, unit_scale: float):
    """Scale-canonicalized F4Splat Gaussian render used only as a physical law."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from src.misc.utils import build_covariance
    from einops import rearrange
    from math import isqrt

    b, v = target_c2w.shape[:2]
    if b != 1:
        raise ValueError(b)
    h, w = scene.image_shape
    near = torch.full((v,), model.near * unit_scale, device=target_c2w.device, dtype=torch.float32)
    far = torch.full((v,), model.far * unit_scale, device=target_c2w.device, dtype=torch.float32)
    extrinsics = target_c2w[0].float().clone()
    intrinsics = target_intrinsics[0].float()
    g = scene.gaussians[0]
    means = g.means.float()
    cov = build_covariance(g.scales.float(), g.rotations.float())
    sh = g.harmonics.float()
    opacity = g.opacities.float()
    render_scale = 1.0 / near
    extrinsics[:, :3, 3] *= render_scale[:, None]
    near = near * render_scale
    far = far * render_scale
    fx = intrinsics[:, 0, 0]; fy = intrinsics[:, 1, 1]
    tan_x = torch.tan(torch.atan(0.5 / fx)); tan_y = torch.tan(torch.atan(0.5 / fy))
    projection = torch.zeros((v, 4, 4), device=extrinsics.device, dtype=torch.float32)
    projection[:, 0, 0] = 1.0 / tan_x; projection[:, 1, 1] = 1.0 / tan_y
    projection[:, 3, 2] = 1.0
    projection[:, 2, 2] = far / (far - near)
    projection[:, 2, 3] = -(far * near) / (far - near)
    projection = rearrange(projection, "b i j -> b j i")
    view = rearrange(extrinsics.inverse(), "b i j -> b j i")
    full_projection = view @ projection
    degree = isqrt(sh.shape[-1]) - 1
    shs = rearrange(sh, "g xyz n -> g n xyz").contiguous()
    row, col = torch.triu_indices(3, 3, device=extrinsics.device)
    outputs = []
    for i in range(v):
        means_i = means * render_scale[i]
        cov_i = cov * render_scale[i].square()
        means2d = torch.zeros_like(means_i, requires_grad=True)
        settings = GaussianRasterizationSettings(
            image_height=h, image_width=w, tanfovx=tan_x[i].item(), tanfovy=tan_y[i].item(),
            bg=torch.zeros(3, device=extrinsics.device), scale_modifier=1.0,
            viewmatrix=view[i], projmatrix=full_projection[i], sh_degree=degree,
            campos=extrinsics[i, :3, 3], prefiltered=False, debug=False,
        )
        rasterizer = GaussianRasterizer(settings)
        image, _ = rasterizer(
            means3D=means_i, means2D=means2d, shs=shs, colors_precomp=None,
            opacities=opacity[:, None], cov3D_precomp=cov_i[:, row, col],
        )
        outputs.append(image)
    return torch.stack(outputs, dim=0).unsqueeze(0)


def scene_native_diffs(a, b) -> dict[str, float]:
    ga, gb = a.gaussians[0], b.gaussians[0]
    out = {}
    # F4Splat's released ``Gaussians_b`` is a plain Python container rather
    # than a dataclass.  Traverse its public attributes generically so the
    # native-identity check depends only on the runtime object shape, not on a
    # project-specific container implementation detail.
    if hasattr(ga, "__dataclass_fields__"):
        names = tuple(ga.__dataclass_fields__)
    elif hasattr(ga, "_fields"):
        names = tuple(ga._fields)
    elif hasattr(ga, "__dict__"):
        names = tuple(sorted(k for k in vars(ga) if not str(k).startswith("_")))
    else:
        raise TypeError(f"unsupported Gaussian container for native identity: {type(ga)!r}")
    for name in names:
        va, vb = getattr(ga, name), getattr(gb, name)
        if torch.is_tensor(va) and torch.is_tensor(vb):
            out[name] = max_abs(va, vb)
    out["context_translation"] = max_abs(a.context_c2w[..., :3, 3], b.context_c2w[..., :3, 3])
    return out


def contract_for(attribute: str, exponent: int, boundary: dict):
    return _urepair.ModuleContract(
        name=f"joint synthesized candidate {attribute}:L^{exponent}",
        module_path=str(boundary["module_path"]),
        method_name=str(boundary["method_name"]),
        output_paths=(
            _urepair.OutputPathRule(
                path=(0, "*", attribute), exponent=int(exponent), label=f"candidate {attribute}:L^{exponent}"
            ),
        ),
        trace_nodes=(f"joint:{attribute}",),
        repair_group="joint_synthesized_output",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-frames", type=int, default=12)
    args = ap.parse_args()
    if sha256(PROTOCOL) != LOCKED_SHA:
        raise RuntimeError("joint synthesis protocol changed after freeze")
    pre = json.loads(PROTOCOL.read_text())
    generator = ROOT / pre["candidate_generator"]
    if sha256(generator) != pre["candidate_generator_sha256"]:
        raise RuntimeError("isolated candidate generator changed after protocol freeze")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")

    # Candidate generation occurs in a separate process which neither receives
    # an expected target attribute nor an expected semantic exponent.
    with tempfile.TemporaryDirectory(prefix="ur3d_joint_f4_") as td:
        gen_out = Path(td) / "candidates.json"
        cmd = [
            sys.executable, str(generator), "--chunk", pre["chunk"], "--scene", pre["scene"],
            "--context-indices", *[str(x) for x in pre["official_context_indices"]],
            "--scales", *[str(x) for x in pre["unit_scales"]],
            "--budget-ratio", str(pre["budget_ratio"]), "--device", args.device, "--out", str(gen_out),
        ]
        subprocess.run(cmd, check=True)
        generated = json.loads(gen_out.read_text())

    reliable = sorted(
        row["attribute"] for row in generated["leaf_orbits"]
        if float(row["best_fit_gap"]) < 0.05 and float(row["fit_margin"]) > 0.15
    )
    if not reliable:
        raise RuntimeError("isolated generator produced no reliable direct Gaussian attributes")
    empirical = {row["attribute"]: row for row in generated["leaf_orbits"] if row["attribute"] in reliable}

    # Guard against accidental semantic-answer imports in the evaluator process.
    forbidden = [
        "reconstruction_contracts", "f4splat_contract_robustness",
        "f4splat_contract_hypothesis_search", "f4splat_port_hypothesis_heldout",
    ]
    loaded_forbidden = sorted(name for name in sys.modules if any(x in name for x in forbidden))
    if loaded_forbidden:
        raise RuntimeError(f"semantic-answer module leaked into joint evaluator: {loaded_forbidden}")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    images = load_images(pre["chunk"], pre["scene"], pre["official_context_indices"]).to(device)
    model = F4SplatHubModel.from_pretrained(str(MODEL_DIR), token=None).eval().to(device)
    with torch.inference_mode():
        encoded = model.encode_context(images, frames_chunk_size=8)
        reference_scene = model.gaussians_from_encoded(encoded, budget_ratio=pre["budget_ratio"])
        target0, intr0 = model.make_trajectory(reference_scene, num_frames=args.num_frames, trajectory="interpolate")
        reference_render = render(model, reference_scene, target0, intr0, unit_scale=1.0)

    thresholds = pre["boundary_thresholds"]
    candidate_rows = {}
    certificates = {}
    for attribute in reliable:
        observed_k = int(empirical[attribute]["best_fit_exponent"])
        for exponent in pre["candidate_exponents"]:
            exponent = int(exponent)
            label = f"{attribute}|L^{exponent}"
            contract = contract_for(attribute, exponent, pre["declared_complete_method_boundary"])
            selected = (contract,) if observed_k != exponent else ()
            plan = _urepair.synthesize_plan(selected, (), source=f"joint F4 contract synthesis {label}")
            state = {"a": 1.0}
            installed = _urepair.install_repair(model, plan, lambda: state["a"])
            try:
                state["a"] = 1.0
                with torch.inference_mode():
                    native_scene = model.gaussians_from_encoded(encoded, budget_ratio=pre["budget_ratio"])
                native = scene_native_diffs(reference_scene, native_scene)
                attr_ref = sample(getattr(native_scene.gaussians[0], attribute))
                observations = []
                repaired_scenes = {}
                for scale in pre["unit_scales"]:
                    scale = float(scale)
                    state["a"] = 1.0 / scale
                    with torch.inference_mode():
                        scene = model.gaussians_from_encoded(scaled_encoded(encoded, scale), budget_ratio=pre["budget_ratio"])
                    observations.append((scale, sample(getattr(scene.gaussians[0], attribute))))
                    repaired_scenes[scale] = scene
                fit = _ut.fit_length_exponent(attr_ref, observations)
            finally:
                installed.close()

            typed_closure = int(fit.exponent) == exponent and float(fit.aggregate_gap) < float(thresholds["typed_gap_lt"])
            rgb = {}; means = {}
            for scale, scene in repaired_scenes.items():
                with torch.inference_mode():
                    target, intr = model.make_trajectory(scene, num_frames=args.num_frames, trajectory="interpolate")
                    image = render(model, scene, target, intr, unit_scale=scale)
                rgb[str(scale)] = float((image.clamp(0, 1) - reference_render.clamp(0, 1)).abs().mean().item())
                means[str(scale)] = rel_l2(scene.gaussians[0].means, reference_scene.gaussians[0].means * scale)

            max_rgb = max(rgb.values()); max_means = max(means.values())
            native_exact = all(v == 0.0 for v in native.values())
            cert = _rv.certify_repair_candidate(
                native_identity=native_exact,
                typed_closure=typed_closure,
                boundary_checks=(
                    _rv.BoundaryLawCheck("rendered_RGB_L0", max_rgb < float(thresholds["rendered_rgb_mae_lt"]), max_rgb, float(thresholds["rendered_rgb_mae_lt"])),
                    _rv.BoundaryLawCheck("Gaussian_means_L1", max_means < float(thresholds["gaussian_means_rel_l2_lt"]), max_means, float(thresholds["gaussian_means_rel_l2_lt"])),
                ),
            )
            certificates[label] = cert
            candidate_rows[label] = {
                "attribute": attribute,
                "hypothesized_exponent": exponent,
                "empirical_raw_best_fit_exponent": observed_k,
                "repair_installed": bool(selected),
                "plan_conversion_count": plan.conversion_count,
                "repaired_empirical_fit": {"best_fit_exponent": fit.exponent, "aggregate_gap": fit.aggregate_gap, "margin": fit.margin},
                "native_identity_max_abs": native,
                "boundary": {"rgb_mae": rgb, "means_rel_l2": means},
                "certificate": cert.to_dict(),
            }
            print(json.dumps({"candidate": label, "accepted": cert.accepted, "raw_k": observed_k, "repair": bool(selected), "fit_k": fit.exponent, "fit_gap": fit.aggregate_gap, "max_rgb": max_rgb, "max_means": max_means}, sort_keys=True), flush=True)

    selection = _rv.select_unique_hypothesis(certificates)
    payload = {
        "metadata": {
            "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": LOCKED_SHA,
            "model": pre["model"], "chunk": pre["chunk"], "scene": pre["scene"],
            "context_indices": pre["official_context_indices"], "scales": pre["unit_scales"],
            "candidate_generator_isolated": True,
            "candidate_generator_imports_unitrepair_contracts": generated["metadata"]["imports_unitrepair_contracts"],
            "candidate_generator_reads_expected_candidate_set": generated["metadata"]["reads_expected_candidate_set"],
            "evaluator_loaded_forbidden_semantic_modules": loaded_forbidden,
            "expected_target_visible_to_runner": pre["expected_target_visible_to_runner"],
            "claim_boundary": pre["claim_boundary"],
        },
        "generated_reliable_attributes": reliable,
        "generator_leaf_orbits": generated["leaf_orbits"],
        "candidate_exponents": pre["candidate_exponents"],
        "candidate_count": len(candidate_rows),
        "selection": selection.to_dict(),
        "candidates": candidate_rows,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"result": str(OUT), "attributes": reliable, "candidate_count": len(candidate_rows), "selection": selection.to_dict()}, indent=2), flush=True)
    if not selection.unique:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

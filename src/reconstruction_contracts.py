"""Sparse physical interface contracts for released feed-forward 3D models.

These are *not* hand-written repair equations.  They state semantic facts that
are already present in the model architecture (depth, disparity, covariance,
etc.).  :mod:`src.unit_repair` compiles the contracts into native-identity unit
conversion hooks.

Keeping the contracts separate from the compiler is important experimentally:
UnitTrace can choose an anomalous interface without knowing the repair factors,
and the same compiler then generates those factors from the declared L^k types.
"""
from __future__ import annotations

from dataclasses import asdict

from .unit_repair import (
    AttributeRule,
    ChannelRule,
    FunctionLiteralContract,
    ModuleContract,
    OutputPathRule,
    RepairPlan,
    TensorPort,
    select_contracts_for_first_leak,
    select_contracts_for_groups,
    synthesize_plan,
)


def depthsplat_contracts(model) -> tuple[tuple[ModuleContract, ...], tuple[FunctionLiteralContract, ...]]:
    modules = (
        ModuleContract(
            name="DepthSplat inverse-depth residual upsampler",
            module_path="depth_predictor.upsampler",
            input_ports=(TensorPort(
                kwarg_name="depth",
                rules=(ChannelRule(-1, label="coarse inverse depth"),),
            ),),
            output_rules=(ChannelRule(-1, label="inverse-depth residual"),),
            trace_nodes=("low_inv", "residual_inv"),
            repair_group="depthsplat_inverse_depth_refiner",
        ),
        ModuleContract(
            name="DepthSplat Gaussian regressor metric-depth channel",
            module_path="gaussian_regressor",
            input_ports=(TensorPort(
                arg_index=0,
                rules=(ChannelRule(+1, start=3, stop=4, label="metric depth"),),
            ),),
            trace_nodes=("metric_depth",),
            repair_group="depthsplat_gaussian_regressor",
        ),
        ModuleContract(
            name="DepthSplat Gaussian metric-size output",
            module_path="gaussian_adapter",
            output_attributes=(
                AttributeRule("covariances", +2),
                AttributeRule("scales", +1, required=False),
            ),
            trace_nodes=("gaussian_cov",),
            repair_group="depthsplat_gaussian_size",
        ),
    )
    literals = (
        FunctionLiteralContract(
            name="DepthSplat projective-warp minimum Z",
            module="src.model.encoder.unimatch.mv_unimatch",
            function="warp_with_pose_depth_candidates",
            kwarg_name="clamp_min_depth",
            exponent=+1,
            default_value=1e-3,
            trace_nodes=("projective_warp",),
        ),
    )
    return modules, literals


def mvsplat_contracts(encoder) -> tuple[tuple[ModuleContract, ...], tuple[FunctionLiteralContract, ...]]:
    disparity_channel = 3 + int(encoder.cfg.depth_unet_feat_dim)
    gpp = int(encoder.cfg.gaussians_per_pixel)
    modules = (
        ModuleContract(
            name="MVSplat full-resolution disparity-refiner input",
            module_path="depth_predictor.refine_unet",
            input_ports=(TensorPort(
                arg_index=0,
                rules=(ChannelRule(
                    -1,
                    start=disparity_channel,
                    stop=disparity_channel + 1,
                    label="coarse disparity",
                ),),
            ),),
            trace_nodes=("coarse_disparity", "refine_feature"),
            repair_group="mvsplat_disparity_refiner",
        ),
        ModuleContract(
            name="MVSplat disparity-refiner output head",
            module_path="depth_predictor.to_disparity",
            output_rules=(ChannelRule(
                -1,
                start=0,
                stop=gpp,
                label="delta disparity",
            ),),
            trace_nodes=("delta_disparity",),
            repair_group="mvsplat_disparity_refiner",
        ),
    )
    literals = (
        FunctionLiteralContract(
            name="MVSplat projective-warp minimum Z",
            module="src.model.encoder.costvolume.depth_predictor_multiview",
            function="warp_with_pose_depth_candidates",
            kwarg_name="clamp_min_depth",
            exponent=+1,
            default_value=1e-3,
            trace_nodes=("projective_warp",),
        ),
    )
    return modules, literals


def f4splat_contracts(model) -> tuple[tuple[ModuleContract, ...], tuple[FunctionLiteralContract, ...]]:
    """Physical contracts at F4Splat's internal 3D-gauge postprocess boundary.

    F4Splat is pose-free, so its meaningful passive unit intervention is on the
    predicted backbone world gauge rather than an external input camera gauge.
    The postprocess forwards predicted 3D means but constructs Gaussian sizes
    with fixed numerical world-length constants.  Means are therefore a
    diagnostic-only L^1 control; only sizes belong to a repair group.
    """
    modules = (
        ModuleContract(
            name="F4Splat predicted Gaussian means diagnostic",
            module_path="encoder",
            method_name="postprocess_3dgs",
            output_paths=(OutputPathRule(
                (0, "*", "means"), +1, label="Gaussian means"
            ),),
            trace_nodes=("f4splat_gaussian_means",),
            repair_group="",
        ),
        ModuleContract(
            name="F4Splat Gaussian metric-size postprocess",
            module_path="encoder",
            method_name="postprocess_3dgs",
            output_paths=(OutputPathRule(
                (0, "*", "scales"), +1, label="Gaussian scales"
            ),),
            trace_nodes=("f4splat_gaussian_scales",),
            repair_group="f4splat_gaussian_size",
        ),
    )
    return modules, ()


def full_depthsplat_plan(model) -> RepairPlan:
    modules, literals = depthsplat_contracts(model)
    return synthesize_plan(modules, literals, source="DepthSplat sparse physical contracts")


def full_mvsplat_plan(encoder) -> RepairPlan:
    modules, literals = mvsplat_contracts(encoder)
    return synthesize_plan(modules, literals, source="MVSplat sparse physical contracts")


def full_f4splat_plan(model) -> RepairPlan:
    """Compile only F4Splat ports that UnitRepair is allowed to change.

    The means contract is diagnostic-only: the backbone gauge intervention
    already makes means obey L^1, so compiling it would double-scale a
    physically correct quantity.  Repair groups are therefore the executable
    distinction between typed observations and permitted interventions.
    """
    modules, literals = f4splat_contracts(model)
    selected = select_contracts_for_groups(("f4splat_gaussian_size",), modules)
    return synthesize_plan(
        selected,
        literals,
        source="F4Splat sparse physical contracts",
    )


def first_leak_depthsplat_plan(model, node: str) -> RepairPlan:
    modules, _ = depthsplat_contracts(model)
    selected = select_contracts_for_first_leak(node, modules)
    return synthesize_plan(selected, source=f"UnitTrace first leak: {node}")


def first_leak_mvsplat_plan(encoder, node: str) -> RepairPlan:
    modules, _ = mvsplat_contracts(encoder)
    selected = select_contracts_for_first_leak(node, modules)
    return synthesize_plan(selected, source=f"UnitTrace first leak: {node}")


def first_leak_f4splat_plan(model, node: str) -> RepairPlan:
    modules, _ = f4splat_contracts(model)
    selected = select_contracts_for_first_leak(node, modules)
    return synthesize_plan(selected, source=f"UnitTrace first leak: {node}")


def plan_to_dict(plan: RepairPlan) -> dict:
    return {
        "source": plan.source,
        "conversion_count": plan.conversion_count,
        "module_contracts": [asdict(x) for x in plan.module_contracts],
        "literal_contracts": [asdict(x) for x in plan.literal_contracts],
        "identity_certificate": plan.identity_certificate(),
    }

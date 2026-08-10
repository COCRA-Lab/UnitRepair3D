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
from pathlib import Path

from .contract_spec import compile_contract_spec
from .unit_repair import (
    FunctionLiteralContract,
    ModuleContract,
    RepairPlan,
    select_contracts_for_first_leak,
    select_contracts_for_groups,
    synthesize_plan,
)


SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"


def depthsplat_contracts(model) -> tuple[tuple[ModuleContract, ...], tuple[FunctionLiteralContract, ...]]:
    compiled = compile_contract_spec(SPEC_DIR / "depthsplat.json", model=model)
    return compiled.module_contracts, compiled.literal_contracts


def mvsplat_contracts(encoder) -> tuple[tuple[ModuleContract, ...], tuple[FunctionLiteralContract, ...]]:
    compiled = compile_contract_spec(SPEC_DIR / "mvsplat.json", model=encoder)
    return compiled.module_contracts, compiled.literal_contracts


def f4splat_contracts(model) -> tuple[tuple[ModuleContract, ...], tuple[FunctionLiteralContract, ...]]:
    """Physical contracts at F4Splat's internal 3D-gauge postprocess boundary.

    The declarative spec marks Gaussian means as a diagnostic-only L^1 port and
    Gaussian scales as the repairable L^1 carrier.
    """
    compiled = compile_contract_spec(SPEC_DIR / "f4splat.json", model=model)
    return compiled.module_contracts, compiled.literal_contracts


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

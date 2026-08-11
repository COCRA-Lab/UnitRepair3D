"""Physical unit ABI linking for compositions of frozen learned components.

The original UnitRepair API assumes one current/reference length-unit ratio is
shared by every repaired interface. That is exactly the right abstraction for a
single globally reparameterized scene, but it is insufficient when a pipeline
contains independently frozen components whose numeric length conventions are
not the same, or when a unit conversion is introduced at an internal API.

This module keeps the original compiler untouched and adds two primitives:

* :func:`link_tensor_units` converts a typed tensor between two numeric unit
  ABIs without changing the represented physical quantity.
* :func:`install_multigauge_repair` installs one compiled RepairPlan while
  resolving a potentially different current/reference ratio per contract.

No semantic type is inferred here. Contract generation and validation remain
separate, and missing gauge bindings fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, TypeAlias

import torch
from torch import Tensor, nn

from .unit_repair import (
    FunctionLiteralContract,
    InstalledRepair,
    ModuleContract,
    RepairPlan,
    ScalarAttributeContract,
    install_repair,
)

RatioValue: TypeAlias = float | Tensor
RatioProvider: TypeAlias = Callable[[], RatioValue]
RatioBinding: TypeAlias = RatioValue | RatioProvider


class _NamedContract(Protocol):
    name: str


@dataclass(frozen=True)
class UnitABI:
    """A named numeric length unit relative to an arbitrary common reference.

    ``length_unit`` is the physical length represented by numeric value 1 in
    this ABI, expressed in any shared positive reference unit. Only ratios are
    observable, so the absolute reference is irrelevant.
    """

    name: str
    length_unit: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("UnitABI.name must be non-empty")
        if not self.length_unit > 0:
            raise ValueError("UnitABI.length_unit must be positive")

    def ratio_to(self, target: "UnitABI") -> float:
        """Return u_source / u_target for numeric source -> target conversion."""
        return float(self.length_unit / target.length_unit)


def link_tensor_units(
    x: Tensor,
    *,
    exponent: int,
    source_unit_over_target_unit: RatioValue,
) -> Tensor:
    """Express the same physical quantity in a target unit ABI.

    If a physical quantity Q has length exponent k and numeric representation
    x_s in source unit u_s, then its target representation is

        x_t = x_s (u_s / u_t)^k.

    This is an ABI conversion, not a learned correction. The ratio must be
    positive and exponent zero is an exact no-op.
    """

    k = int(exponent)
    if k == 0:
        return x
    ratio = torch.as_tensor(
        source_unit_over_target_unit, dtype=x.dtype, device=x.device
    )
    if torch.any(ratio <= 0):
        raise ValueError("unit ABI ratio must be positive")
    return x * ratio.pow(k)


def _provider(binding: RatioBinding) -> RatioProvider:
    if callable(binding):
        return binding
    return lambda value=binding: value


class UnitGaugeRegistry:
    """Fail-closed local gauge bindings for compiled physical contracts.

    Lookup precedence is contract name, repair group (for module/scalar
    contracts), then the explicit ``default`` binding. This allows a whole
    repair group to share one local ABI while still permitting a single
    contract to override it.
    """

    def __init__(
        self,
        bindings: Mapping[str, RatioBinding],
        *,
        default: RatioBinding | None = None,
    ) -> None:
        self._bindings = {str(k): _provider(v) for k, v in bindings.items()}
        self._default = None if default is None else _provider(default)

    def provider_for(
        self,
        contract: ModuleContract | FunctionLiteralContract | ScalarAttributeContract,
    ) -> RatioProvider:
        if contract.name in self._bindings:
            return self._bindings[contract.name]
        group = getattr(contract, "repair_group", "")
        if group and group in self._bindings:
            return self._bindings[group]
        if self._default is not None:
            return self._default
        label = f"{contract.name!r}"
        if group:
            label += f" (repair_group={group!r})"
        raise KeyError(f"no local unit-gauge binding for contract {label}")

    def snapshot(
        self,
        plan: RepairPlan,
    ) -> dict[str, float]:
        """Evaluate every plan binding once for a machine-readable audit snapshot."""
        rows: dict[str, float] = {}
        all_contracts = (
            *plan.module_contracts,
            *plan.literal_contracts,
            *plan.scalar_attribute_contracts,
        )
        for contract in all_contracts:
            value = self.provider_for(contract)()
            t = torch.as_tensor(value)
            if t.numel() != 1:
                raise TypeError(f"local gauge for {contract.name!r} must be scalar")
            scalar = float(t.item())
            if scalar <= 0:
                raise ValueError(f"local gauge for {contract.name!r} must be positive")
            rows[contract.name] = scalar
        return rows


@dataclass
class MultiGaugeInstalledRepair:
    """Composite handle for independently installed local-gauge wrappers."""

    installed: list[InstalledRepair]

    def close(self) -> None:
        for item in reversed(self.installed):
            item.close()
        self.installed.clear()


def install_multigauge_repair(
    root: nn.Module,
    plan: RepairPlan,
    gauges: UnitGaugeRegistry,
) -> MultiGaugeInstalledRepair:
    """Install a RepairPlan using a separately resolved ratio per contract.

    The implementation deliberately delegates each single-contract subplan to
    the already-tested :func:`install_repair` compiler. Thus the multi-gauge
    extension changes gauge routing, not conversion semantics.
    """

    installed: list[InstalledRepair] = []
    try:
        for contract in plan.module_contracts:
            subplan = RepairPlan(
                module_contracts=(contract,),
                source=f"{plan.source}; local ABI:{contract.name}",
            )
            installed.append(
                install_repair(root, subplan, gauges.provider_for(contract))
            )
        for contract in plan.literal_contracts:
            subplan = RepairPlan(
                literal_contracts=(contract,),
                source=f"{plan.source}; local ABI:{contract.name}",
            )
            installed.append(
                install_repair(root, subplan, gauges.provider_for(contract))
            )
        for contract in plan.scalar_attribute_contracts:
            subplan = RepairPlan(
                scalar_attribute_contracts=(contract,),
                source=f"{plan.source}; local ABI:{contract.name}",
            )
            installed.append(
                install_repair(root, subplan, gauges.provider_for(contract))
            )
    except Exception:
        for item in reversed(installed):
            item.close()
        raise
    return MultiGaugeInstalledRepair(installed)

"""Physical unit ABI linking for compositions of frozen learned components.

The original UnitRepair API assumes one current/reference length-unit ratio is
shared by every repaired interface. That is exactly the right abstraction for a
single globally reparameterized scene, but it is insufficient when a pipeline
contains independently frozen components whose numeric length conventions are
not the same, or when a unit conversion is introduced at an internal API.

This module keeps the original compiler untouched and adds three primitives:

* :func:`link_tensor_units` converts a typed tensor between two numeric unit
  ABIs without changing the represented physical quantity.
* :class:`PhysicalInterfaceLink` bundles multiple `L^k` carriers into one composable source/target ABI boundary.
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


@dataclass(frozen=True)
class TypedPhysicalPort:
    """One named physical carrier crossing a software interface.

    ``exponent`` is the length exponent ``k`` in ``L^k``.  A port is deliberately
    just a name plus a physical exponent: shapes, dtypes, and application-level
    semantics remain responsibilities of the surrounding model adapter.
    """

    name: str
    exponent: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("TypedPhysicalPort.name must be non-empty")
        object.__setattr__(self, "exponent", int(self.exponent))


@dataclass(frozen=True)
class PhysicalInterfaceLink:
    """A composable ABI link for all typed carriers on one component boundary.

    The link says that the *same physical quantities* are emitted in ``source``
    numerical units and consumed in ``target`` numerical units.  Different ports
    may carry different powers of length, so one interface can convert depth
    (``L^1``), inverse depth (``L^-1``), covariance (``L^2``), and appearance
    (``L^0``) with one shared world-gauge ratio.

    This is intentionally a software-linking primitive rather than a semantic
    inference primitive.  Unknown ports fail closed; callers must provide the
    physical exponents by declaration or an independently certified synthesis
    procedure.
    """

    name: str
    source: UnitABI
    target: UnitABI
    ports: tuple[TypedPhysicalPort, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PhysicalInterfaceLink.name must be non-empty")
        names = [p.name for p in self.ports]
        if not names:
            raise ValueError("PhysicalInterfaceLink requires at least one typed port")
        if len(set(names)) != len(names):
            raise ValueError("PhysicalInterfaceLink port names must be unique")

    @property
    def source_unit_over_target_unit(self) -> float:
        return self.source.ratio_to(self.target)

    def port(self, name: str) -> TypedPhysicalPort:
        for item in self.ports:
            if item.name == name:
                return item
        raise KeyError(f"unknown physical ABI port {name!r} on {self.name!r}")

    def factor(self, name: str) -> float:
        """Return the numeric source -> target factor for one typed port."""
        p = self.port(name)
        return float(self.source_unit_over_target_unit ** p.exponent)

    def convert(self, name: str, x: Tensor) -> Tensor:
        """Convert one named carrier while preserving its physical quantity."""
        p = self.port(name)
        return link_tensor_units(
            x,
            exponent=p.exponent,
            source_unit_over_target_unit=self.source_unit_over_target_unit,
        )

    def inverse(self, *, name: str | None = None) -> "PhysicalInterfaceLink":
        return PhysicalInterfaceLink(
            name=name or f"inverse({self.name})",
            source=self.target,
            target=self.source,
            ports=self.ports,
        )

    def compose(
        self,
        next_link: "PhysicalInterfaceLink",
        *,
        name: str | None = None,
    ) -> "PhysicalInterfaceLink":
        """Compose two adjacent links and fail closed on incompatible ABIs/ports."""
        if self.target != next_link.source:
            raise ValueError(
                "cannot compose physical ABI links with different intermediate ABIs"
            )
        left = {(p.name, p.exponent) for p in self.ports}
        right = {(p.name, p.exponent) for p in next_link.ports}
        if left != right:
            raise ValueError(
                "cannot compose physical ABI links with different typed port sets"
            )
        return PhysicalInterfaceLink(
            name=name or f"{self.name}>>{next_link.name}",
            source=self.source,
            target=next_link.target,
            ports=self.ports,
        )

    def certificate(self) -> dict:
        """Return a deterministic audit record of every typed conversion factor."""
        ratio = self.source_unit_over_target_unit
        rows = [
            {
                "port": p.name,
                "length_exponent": p.exponent,
                "factor": float(ratio ** p.exponent),
            }
            for p in self.ports
        ]
        return {
            "name": self.name,
            "source_abi": {
                "name": self.source.name,
                "length_unit": self.source.length_unit,
            },
            "target_abi": {
                "name": self.target.name,
                "length_unit": self.target.length_unit,
            },
            "source_unit_over_target_unit": ratio,
            "ports": rows,
            "exact_identity_link": self.source == self.target,
        }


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

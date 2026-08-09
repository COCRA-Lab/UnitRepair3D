"""Contract-driven runtime tracing of physical tensor ports.

This module is the bridge between UnitTrace's numerical exponent fitting and
UnitRepair's sparse physical contracts.  It deliberately traces only ports for
which a semantic length exponent is declared.  Hidden neural activations need
no unit annotation.

Given a frozen model and a tuple of :class:`ModuleContract` objects, the tracer
wraps the declared module interfaces without editing model source, records the
specified channel slices/structured attributes, and then tests the metamorphic
law

    z(s) = s**k z(1)

for the declared length exponent k.  The first failing *typed port* therefore
localizes a violated physical contract without assigning units to arbitrary
latent features.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn

from .unit_repair import ChannelRule, ModuleContract, OutputPathRule, TensorPort
from .unit_trace import expected_exponent_gap, fit_length_exponent


@dataclass(frozen=True)
class TypedEndpoint:
    """One semantically typed tensor slice at a learned module boundary."""

    key: str
    contract_name: str
    repair_group: str
    module_path: str
    side: str
    semantic_exponent: int
    label: str


@dataclass(frozen=True)
class TypedPortFit:
    endpoint: TypedEndpoint
    execution_index: int
    best_fit_exponent: int
    best_fit_gap: float
    semantic_gap: float
    runner_up_exponent: int
    runner_up_gap: float
    fit_margin: float

    def failed(self, semantic_gap_threshold: float = 0.05) -> bool:
        return (
            self.best_fit_exponent != self.endpoint.semantic_exponent
            or self.semantic_gap > semantic_gap_threshold
        )


def _resolve_module(root: nn.Module, path: str) -> nn.Module:
    node: nn.Module = root
    for piece in path.split("."):
        node = getattr(node, piece)
        if not isinstance(node, nn.Module):
            raise TypeError(f"{path}: {piece} does not resolve to nn.Module")
    return node


def _slice_rule(x: Tensor, rule: ChannelRule) -> Tensor:
    if rule.whole_tensor:
        return x
    dim = rule.channel_dim % x.ndim
    index = [slice(None)] * x.ndim
    index[dim] = slice(rule.start, rule.stop)
    return x[tuple(index)]


def _sample(x: Tensor, max_elements: int) -> Tensor:
    y = x.detach().float().reshape(-1).cpu()
    if y.numel() <= max_elements:
        return y
    idx = torch.linspace(0, y.numel() - 1, max_elements, dtype=torch.float64).long()
    return y[idx]


def _rule_label(rule: ChannelRule, fallback: str) -> str:
    return rule.label.strip() or fallback


def _port_id(port: TensorPort) -> str:
    return f"arg{port.arg_index}" if port.arg_index is not None else f"kw:{port.kwarg_name}"


def _values_at_output_path(output, path: Sequence[int | str], *, required: bool) -> list[Tensor]:
    """Resolve one declarative nested-output path into one or more tensors."""
    if not path:
        if torch.is_tensor(output):
            return [output]
        if required:
            raise TypeError(f"typed output path leaf is not Tensor: {type(output)!r}")
        return []
    head, *tail = path
    if head == "*":
        if not isinstance(output, (list, tuple)):
            if required:
                raise TypeError(f"typed wildcard expects sequence, got {type(output)!r}")
            return []
        values: list[Tensor] = []
        for item in output:
            values.extend(_values_at_output_path(item, tail, required=required))
        return values
    if isinstance(head, int):
        if not isinstance(output, (list, tuple)) or not (-len(output) <= head < len(output)):
            if required:
                raise IndexError(f"typed output index {head} unavailable on {type(output)!r}")
            return []
        return _values_at_output_path(output[head], tail, required=required)
    if isinstance(output, Mapping):
        if head not in output:
            if required:
                raise KeyError(f"typed output key {head!r} unavailable")
            return []
        return _values_at_output_path(output[head], tail, required=required)
    if not hasattr(output, head):
        if required:
            raise AttributeError(f"typed output attribute {head!r} unavailable on {type(output)!r}")
        return []
    return _values_at_output_path(getattr(output, head), tail, required=required)


class ContractPortTracer:
    """Temporarily capture all typed ports declared by ModuleContracts.

    Wrapping ``forward`` rather than registering only PyTorch hooks mirrors the
    repair compiler: some released research code invokes ``child.forward``
    directly and would otherwise bypass hooks.
    """

    def __init__(
        self,
        root: nn.Module,
        contracts: Iterable[ModuleContract],
        *,
        max_elements_per_endpoint: int = 100_000,
    ) -> None:
        self.root = root
        self.contracts = tuple(contracts)
        self.max_elements = int(max_elements_per_endpoint)
        if self.max_elements <= 0:
            raise ValueError("max_elements_per_endpoint must be positive")
        self._restorers: list[tuple[nn.Module, str, object]] = []
        self._captures: dict[str, list[Tensor]] = {}
        self._endpoints: dict[str, TypedEndpoint] = {}
        self._execution_order: list[str] = []

    @property
    def endpoints(self) -> Mapping[str, TypedEndpoint]:
        return self._endpoints

    def clear(self) -> None:
        self._captures.clear()
        self._execution_order.clear()

    def _record(self, endpoint: TypedEndpoint, value: Tensor) -> None:
        if not torch.is_tensor(value):
            raise TypeError(f"typed endpoint {endpoint.key} is not a Tensor")
        if endpoint.key not in self._captures:
            self._execution_order.append(endpoint.key)
            self._captures[endpoint.key] = []
            self._endpoints[endpoint.key] = endpoint
        self._captures[endpoint.key].append(_sample(value, self.max_elements))

    def install(self) -> "ContractPortTracer":
        if self._restorers:
            raise RuntimeError("tracer already installed")

        # Group contracts by module path so one wrapper can capture multiple
        # semantic views of the same released module (e.g. dimensional and
        # dimensionless Gaussian output attributes tied to different groups).
        by_path: dict[tuple[str, str], list[ModuleContract]] = {}
        for contract in self.contracts:
            by_path.setdefault((contract.module_path, contract.method_name), []).append(contract)

        for (path, method_name), contracts in by_path.items():
            module = _resolve_module(self.root, path)
            if not hasattr(module, method_name):
                raise AttributeError(f"{path}: module has no method {method_name!r}")
            original_forward = getattr(module, method_name)

            def make_forward(
                module_path: str,
                method: str,
                cs: tuple[ModuleContract, ...],
                original,
            ):
                @wraps(original)
                def traced_forward(*args, **kwargs):
                    for ci, contract in enumerate(cs):
                        for pi, port in enumerate(contract.input_ports):
                            if port.arg_index is not None:
                                if port.arg_index >= len(args):
                                    raise IndexError(
                                        f"{contract.name}: missing positional argument {port.arg_index}"
                                    )
                                value = args[port.arg_index]
                            else:
                                if port.kwarg_name not in kwargs:
                                    raise KeyError(
                                        f"{contract.name}: missing kwarg {port.kwarg_name}"
                                    )
                                value = kwargs[port.kwarg_name]
                            for ri, rule in enumerate(port.rules):
                                label = _rule_label(rule, f"rule{ri}")
                                key = f"{module_path}|c{ci}|input:{_port_id(port)}|{label}"
                                endpoint = TypedEndpoint(
                                    key=key,
                                    contract_name=contract.name,
                                    repair_group=contract.repair_group,
                                    module_path=module_path,
                                    side=f"input:{_port_id(port)}",
                                    semantic_exponent=int(rule.exponent),
                                    label=label,
                                )
                                self._record(endpoint, _slice_rule(value, rule))

                    out = original(*args, **kwargs)

                    for ci, contract in enumerate(cs):
                        for ri, rule in enumerate(contract.output_rules):
                            if not torch.is_tensor(out):
                                raise TypeError(
                                    f"{contract.name}: tensor output rule requires Tensor output"
                                )
                            label = _rule_label(rule, f"rule{ri}")
                            key = f"{module_path}|c{ci}|output|{label}"
                            endpoint = TypedEndpoint(
                                key=key,
                                contract_name=contract.name,
                                repair_group=contract.repair_group,
                                module_path=module_path,
                                side="output",
                                semantic_exponent=int(rule.exponent),
                                label=label,
                            )
                            self._record(endpoint, _slice_rule(out, rule))
                        for ai, rule in enumerate(contract.output_attributes):
                            if not hasattr(out, rule.attribute):
                                if rule.required:
                                    raise AttributeError(
                                        f"{contract.name}: output has no attribute {rule.attribute}"
                                    )
                                continue
                            label = rule.attribute
                            key = f"{module_path}|c{ci}|output.{rule.attribute}|{label}"
                            endpoint = TypedEndpoint(
                                key=key,
                                contract_name=contract.name,
                                repair_group=contract.repair_group,
                                module_path=module_path,
                                side=f"output.{rule.attribute}",
                                semantic_exponent=int(rule.exponent),
                                label=label,
                            )
                            self._record(endpoint, getattr(out, rule.attribute))
                        for oi, rule in enumerate(contract.output_paths):
                            label = rule.label.strip() or "/".join(map(str, rule.path))
                            key = f"{module_path}#{method}|c{ci}|output_path:{'/'.join(map(str, rule.path))}|{label}"
                            endpoint = TypedEndpoint(
                                key=key,
                                contract_name=contract.name,
                                repair_group=contract.repair_group,
                                module_path=module_path,
                                side=f"output_path:{'/'.join(map(str, rule.path))}",
                                semantic_exponent=int(rule.exponent),
                                label=label,
                            )
                            for value in _values_at_output_path(
                                out, rule.path, required=rule.required
                            ):
                                self._record(endpoint, value)
                    return out

                return traced_forward

            setattr(module, method_name, make_forward(path, method_name, tuple(contracts), original_forward))
            self._restorers.append((module, method_name, original_forward))
        return self

    def snapshot(self) -> dict[str, Tensor]:
        """Return one flat sampled tensor per endpoint in execution order."""
        out = {}
        for key in self._execution_order:
            chunks = self._captures[key]
            out[key] = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        return out

    def execution_order(self) -> tuple[str, ...]:
        return tuple(self._execution_order)

    def close(self) -> None:
        for module, method_name, original in reversed(self._restorers):
            setattr(module, method_name, original)
        self._restorers.clear()


def fit_contract_ports(
    endpoints: Mapping[str, TypedEndpoint],
    execution_order: Sequence[str],
    reference: Mapping[str, Tensor],
    observations: Iterable[tuple[float, Mapping[str, Tensor]]],
) -> list[TypedPortFit]:
    """Fit empirical exponents and semantic gaps for captured typed ports."""
    obs = [(float(s), values) for s, values in observations]
    if not obs:
        raise ValueError("at least one scaled capture is required")
    rows: list[TypedPortFit] = []
    for index, key in enumerate(execution_order):
        if key not in endpoints or key not in reference:
            raise KeyError(f"missing reference metadata for typed endpoint {key}")
        samples = []
        for scale, values in obs:
            if key not in values:
                raise KeyError(f"scaled capture at s={scale} misses endpoint {key}")
            samples.append((scale, values[key]))
        fit = fit_length_exponent(reference[key], samples)
        endpoint = endpoints[key]
        rows.append(TypedPortFit(
            endpoint=endpoint,
            execution_index=index,
            best_fit_exponent=fit.exponent,
            best_fit_gap=fit.aggregate_gap,
            semantic_gap=expected_exponent_gap(
                reference[key], samples, endpoint.semantic_exponent
            ),
            runner_up_exponent=fit.runner_up_exponent,
            runner_up_gap=fit.runner_up_gap,
            fit_margin=fit.margin,
        ))
    return rows


def first_failing_typed_port(
    rows: Sequence[TypedPortFit],
    *,
    semantic_gap_threshold: float = 0.05,
) -> TypedPortFit | None:
    """Return the earliest semantically typed port that violates its contract."""
    for row in sorted(rows, key=lambda x: x.execution_index):
        if row.failed(semantic_gap_threshold):
            return row
    return None


def failing_repair_groups(
    rows: Sequence[TypedPortFit],
    *,
    semantic_gap_threshold: float = 0.05,
) -> tuple[str, ...]:
    """Return repair groups touched by failing typed ports, in execution order.

    Selection is intentionally performed on the raw scale orbit rather than
    greedily after each repair.  Fixing an upstream interface can make a
    downstream *input* recover its nominal exponent even when the unrestricted
    learned map behind that input remains unit-sensitive.  Collecting the raw
    failing frontier avoids losing that evidence through causal masking.

    Empty repair-group labels are diagnostic-only and are ignored.
    """
    groups: list[str] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda x: x.execution_index):
        group = row.endpoint.repair_group
        if group and group not in seen and row.failed(semantic_gap_threshold):
            groups.append(group)
            seen.add(group)
    return tuple(groups)


def rows_to_dict(rows: Sequence[TypedPortFit], threshold: float = 0.05) -> list[dict]:
    return [
        {
            "execution_index": row.execution_index,
            "key": row.endpoint.key,
            "contract_name": row.endpoint.contract_name,
            "repair_group": row.endpoint.repair_group,
            "module_path": row.endpoint.module_path,
            "side": row.endpoint.side,
            "label": row.endpoint.label,
            "semantic_exponent": row.endpoint.semantic_exponent,
            "best_fit_exponent": row.best_fit_exponent,
            "best_fit_gap": row.best_fit_gap,
            "semantic_gap": row.semantic_gap,
            "runner_up_exponent": row.runner_up_exponent,
            "runner_up_gap": row.runner_up_gap,
            "fit_margin": row.fit_margin,
            "failed": row.failed(threshold),
        }
        for row in rows
    ]

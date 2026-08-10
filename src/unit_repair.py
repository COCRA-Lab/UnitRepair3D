"""Declarative, native-identity dimensional repair for frozen neural geometry code.

UnitRepair turns sparse physical contracts at *learned interfaces* into runtime
unit-conversion hooks.  It is deliberately interface-level rather than a claim
that arbitrary neural code can be assigned physical dimensions automatically.

Let ``a`` be the current/reference inverse-length ratio, so a -> a/s under a
passive world-length rescaling x -> s x.  A quantity with length exponent k is
converted to checkpoint/reference numerical units as

    x_ref = x * a**k,

and converted back as

    x = x_ref * a**(-k).

Consequently every synthesized conversion is the exact identity at a=1.  A
frozen arbitrary learned map can therefore be wrapped without changing its
native checkpoint function, while its declared dimensional ports transform
consistently under unit changes.

The module also exposes the simpler correction law used by UnitTrace: if an
activation empirically scales as L^k_obs but its semantic contract is L^k_tgt,
then multiplying it by ``a**(k_obs-k_tgt)`` changes its transformation law to
L^k_tgt and is again exactly identity at a=1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
import importlib
from typing import Callable, Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ChannelRule:
    """Physical length exponent for a contiguous channel slice.

    ``start=None, stop=None`` denotes the whole tensor.  Otherwise the rule is
    applied on ``channel_dim`` using Python slice semantics.
    """

    exponent: int
    start: int | None = None
    stop: int | None = None
    channel_dim: int = 1
    label: str = ""

    @property
    def whole_tensor(self) -> bool:
        return self.start is None and self.stop is None


@dataclass(frozen=True)
class TensorPort:
    """A tensor argument or output carrying one or more dimensional channels."""

    rules: tuple[ChannelRule, ...]
    arg_index: int | None = None
    kwarg_name: str | None = None

    def __post_init__(self) -> None:
        if (self.arg_index is None) == (self.kwarg_name is None):
            raise ValueError("TensorPort needs exactly one of arg_index or kwarg_name")


@dataclass(frozen=True)
class AttributeRule:
    """Dimensional rule for one tensor attribute of a structured module output."""

    attribute: str
    exponent: int
    required: bool = True


@dataclass(frozen=True)
class OutputPathRule:
    """Dimensional rule for a tensor nested inside a structured method output.

    Path components can be integer sequence indices, mapping keys / object
    attributes, or ``"*"`` to map over every element of a list/tuple.  This
    keeps the compiler declarative for interfaces such as
    ``(list[Gaussian], aux) -> each Gaussian.scales``.
    """

    path: tuple[int | str, ...]
    exponent: int
    required: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("OutputPathRule.path must not be empty")


@dataclass(frozen=True)
class ModuleContract:
    """Sparse physical contract for one frozen learned module.

    Input ports are converted *to* checkpoint units before the module. Tensor
    outputs / structured attributes are converted *from* checkpoint units after
    the module.
    """

    name: str
    module_path: str
    method_name: str = "forward"
    input_ports: tuple[TensorPort, ...] = ()
    output_rules: tuple[ChannelRule, ...] = ()
    output_attributes: tuple[AttributeRule, ...] = ()
    output_paths: tuple[OutputPathRule, ...] = ()
    trace_nodes: tuple[str, ...] = ()
    repair_group: str = ""


@dataclass(frozen=True)
class FunctionLiteralContract:
    """Dimensionful numeric default at a Python function boundary.

    The wrapped function receives the current-unit value of ``kwarg_name``.  A
    reference numeric literal with exponent k is mapped to current units with
    ``a**(-k)``.  The original callable is restored by ``InstalledRepair.close``.
    """

    name: str
    module: str
    function: str
    kwarg_name: str
    exponent: int
    default_value: float
    trace_nodes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScalarAttributeContract:
    """Dimensionful scalar attribute consumed inside a frozen module method.

    The attribute value present when the repair is installed is treated as the
    checkpoint/reference numerical value. During each call it is expressed in
    current units as ``value_ref * a**(-k)`` and restored immediately after the
    call. This supports explicit checkpoint unit carriers without storing a
    model-specific numerical repair factor in the contract.
    """

    name: str
    module_path: str
    attribute: str
    exponent: int
    method_name: str = "forward"
    trace_nodes: tuple[str, ...] = ()
    repair_group: str = ""


@dataclass(frozen=True)
class RepairPlan:
    module_contracts: tuple[ModuleContract, ...] = ()
    literal_contracts: tuple[FunctionLiteralContract, ...] = ()
    source: str = "semantic_contract"
    scalar_attribute_contracts: tuple[ScalarAttributeContract, ...] = ()

    @property
    def conversion_count(self) -> int:
        n = 0
        for c in self.module_contracts:
            n += sum(len(p.rules) for p in c.input_ports)
            n += len(c.output_rules) + len(c.output_attributes) + len(c.output_paths)
        return n + len(self.literal_contracts) + len(self.scalar_attribute_contracts)

    def identity_certificate(self) -> dict:
        """Machine-readable algebraic certificate for the native gauge a=1."""
        powers: list[dict] = []
        for c in self.module_contracts:
            for p in c.input_ports:
                for r in p.rules:
                    powers.append({"contract": c.name, "side": "input", "power_of_a": r.exponent})
            for r in c.output_rules:
                powers.append({"contract": c.name, "side": "output", "power_of_a": -r.exponent})
            for r in c.output_attributes:
                powers.append({"contract": c.name, "side": f"output.{r.attribute}", "power_of_a": -r.exponent})
            for r in c.output_paths:
                powers.append({
                    "contract": c.name,
                    "side": "output_path:" + "/".join(map(str, r.path)),
                    "power_of_a": -r.exponent,
                })
        for c in self.literal_contracts:
            powers.append({"contract": c.name, "side": f"literal.{c.kwarg_name}", "power_of_a": -c.exponent})
        for c in self.scalar_attribute_contracts:
            powers.append({
                "contract": c.name,
                "side": "attribute." + ((c.module_path + ".") if c.module_path else "") + c.attribute,
                "power_of_a": -c.exponent,
            })
        return {
            "native_inverse_length_ratio": 1.0,
            "all_factors_at_native_gauge": [1.0 for _ in powers],
            "conversions": powers,
            "exact_identity_by_construction": True,
        }


@dataclass
class InstalledRepair:
    handles: list = field(default_factory=list)
    restorers: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()
        for restore in reversed(self.restorers):
            restore()
        self.restorers.clear()


def correction_power(observed_exponent: int, target_exponent: int) -> int:
    """Power p in a**p that maps L^k_obs to L^k_target.

    Since a itself has exponent -1, multiplying by a**p changes the observed
    exponent from k_obs to k_obs-p.  Therefore p=k_obs-k_target.
    """
    return int(observed_exponent) - int(target_exponent)


def apply_empirical_correction(
    x: Tensor,
    inverse_length_ratio: Tensor | float,
    observed_exponent: int,
    target_exponent: int,
) -> Tensor:
    a = torch.as_tensor(inverse_length_ratio, dtype=x.dtype, device=x.device)
    return x * a.pow(correction_power(observed_exponent, target_exponent))


def _factor(a: Tensor | float, x: Tensor, power: int) -> Tensor:
    av = torch.as_tensor(a, dtype=x.dtype, device=x.device)
    if torch.any(av <= 0):
        raise ValueError("inverse-length unit ratio must be positive")
    return av.pow(int(power))


def convert_tensor(
    x: Tensor,
    inverse_length_ratio: Tensor | float,
    rules: Sequence[ChannelRule],
    *,
    to_reference: bool,
) -> Tensor:
    """Apply a set of non-overlapping dimensional channel conversions."""
    if not rules:
        return x
    y = x.clone()
    seen: set[tuple[int, int | None, int | None]] = set()
    for rule in rules:
        power = rule.exponent if to_reference else -rule.exponent
        if power == 0:
            continue
        if rule.whole_tensor:
            if len(rules) != 1:
                raise ValueError("whole-tensor rule cannot be mixed with channel-slice rules")
            y = y * _factor(inverse_length_ratio, y, power)
            continue
        dim = rule.channel_dim % y.ndim
        key = (dim, rule.start, rule.stop)
        if key in seen:
            raise ValueError(f"duplicate channel rule {key}")
        seen.add(key)
        index = [slice(None)] * y.ndim
        index[dim] = slice(rule.start, rule.stop)
        idx = tuple(index)
        y[idx] = y[idx] * _factor(inverse_length_ratio, y[idx], power)
    return y


def _resolve_module(root: nn.Module, path: str) -> nn.Module:
    node: nn.Module = root
    if not path:
        return node
    for piece in path.split("."):
        node = getattr(node, piece)
        if not isinstance(node, nn.Module):
            raise TypeError(f"{path}: {piece} does not resolve to nn.Module")
    return node


def _replace_tensor_attribute(output, attribute: str, value: Tensor):
    """Rebuild namedtuple/dataclass-like outputs used by Gaussian adapters."""
    if hasattr(output, "_replace"):
        return output._replace(**{attribute: value})
    values = {}
    if hasattr(output, "__dataclass_fields__"):
        for name in output.__dataclass_fields__:
            values[name] = getattr(output, name)
    else:
        # Common Gaussian container: reconstruct from public tensor attributes.
        for name in ("means", "covariances", "harmonics", "opacities", "scales", "rotations"):
            if hasattr(output, name):
                values[name] = getattr(output, name)
    if not values:
        raise TypeError(f"cannot reconstruct output type {type(output)!r}")
    values[attribute] = value
    return type(output)(**values)


def _convert_output_path(
    output,
    path: Sequence[int | str],
    inverse_length_ratio: Tensor | float,
    exponent: int,
    *,
    required: bool = True,
):
    """Functionally replace tensors selected by one nested output path."""
    if not path:
        if not torch.is_tensor(output):
            if required:
                raise TypeError(f"output path leaf is not Tensor: {type(output)!r}")
            return output
        return convert_tensor(
            output, inverse_length_ratio, (ChannelRule(exponent),), to_reference=False
        )

    head, *tail = path
    if head == "*":
        if not isinstance(output, (list, tuple)):
            if required:
                raise TypeError(f"wildcard output path expects sequence, got {type(output)!r}")
            return output
        values = [
            _convert_output_path(x, tail, inverse_length_ratio, exponent, required=required)
            for x in output
        ]
        return tuple(values) if isinstance(output, tuple) else values

    if isinstance(head, int):
        if not isinstance(output, (list, tuple)) or not (-len(output) <= head < len(output)):
            if required:
                raise IndexError(f"output path index {head} unavailable on {type(output)!r}")
            return output
        values = list(output)
        values[head] = _convert_output_path(
            values[head], tail, inverse_length_ratio, exponent, required=required
        )
        return tuple(values) if isinstance(output, tuple) else values

    if isinstance(output, Mapping):
        if head not in output:
            if required:
                raise KeyError(f"output path key {head!r} unavailable")
            return output
        values = dict(output)
        values[head] = _convert_output_path(
            values[head], tail, inverse_length_ratio, exponent, required=required
        )
        try:
            return type(output)(values)
        except Exception:
            return values

    if not hasattr(output, head):
        if required:
            raise AttributeError(f"output path attribute {head!r} unavailable on {type(output)!r}")
        return output
    value = _convert_output_path(
        getattr(output, head), tail, inverse_length_ratio, exponent, required=required
    )
    return _replace_tensor_attribute(output, head, value)


def install_repair(
    root: nn.Module,
    plan: RepairPlan,
    inverse_length_ratio: Callable[[], Tensor | float],
) -> InstalledRepair:
    """Compile a RepairPlan into call-path-agnostic runtime wrappers.

    Wrapping ``module.forward`` (instead of only registering PyTorch hooks) is
    intentional: released research models sometimes invoke ``child.forward``
    directly, which bypasses ``nn.Module.__call__`` and its hooks. The compiled
    repair therefore encloses the declared learned interface under either call
    path without editing model source.
    """
    installed = InstalledRepair()

    for contract in plan.module_contracts:
        module = _resolve_module(root, contract.module_path)
        if not hasattr(module, contract.method_name):
            raise AttributeError(f"{contract.name}: module has no method {contract.method_name!r}")
        original_forward = getattr(module, contract.method_name)

        def make_forward(c: ModuleContract, original: Callable):
            @wraps(original)
            def repaired_forward(*args, **kwargs):
                args = list(args)
                kwargs = dict(kwargs)
                a = inverse_length_ratio()

                for port in c.input_ports:
                    if port.arg_index is not None:
                        if port.arg_index >= len(args):
                            raise IndexError(
                                f"{c.name}: missing positional argument {port.arg_index}"
                            )
                        args[port.arg_index] = convert_tensor(
                            args[port.arg_index], a, port.rules, to_reference=True
                        )
                    else:
                        if port.kwarg_name not in kwargs:
                            raise KeyError(f"{c.name}: missing kwarg {port.kwarg_name}")
                        kwargs[port.kwarg_name] = convert_tensor(
                            kwargs[port.kwarg_name], a, port.rules, to_reference=True
                        )

                out = original(*tuple(args), **kwargs)
                if c.output_rules:
                    if not torch.is_tensor(out):
                        raise TypeError(f"{c.name}: tensor output rules require Tensor output")
                    out = convert_tensor(out, a, c.output_rules, to_reference=False)
                for rule in c.output_attributes:
                    if not hasattr(out, rule.attribute):
                        if rule.required:
                            raise AttributeError(f"{c.name}: output has no attribute {rule.attribute}")
                        continue
                    value = getattr(out, rule.attribute)
                    converted = convert_tensor(
                        value, a, (ChannelRule(rule.exponent),), to_reference=False
                    )
                    out = _replace_tensor_attribute(out, rule.attribute, converted)
                for rule in c.output_paths:
                    out = _convert_output_path(
                        out, rule.path, a, rule.exponent, required=rule.required
                    )
                return out

            return repaired_forward

        # Wrap the complete interface itself rather than relying on PyTorch
        # hooks. Released research code may call child.forward(...) directly,
        # bypassing nn.Module.__call__ and all registered forward hooks.
        setattr(module, contract.method_name, make_forward(contract, original_forward))
        installed.restorers.append(
            lambda m=module, n=contract.method_name, f=original_forward: setattr(m, n, f)
        )

    for contract in plan.literal_contracts:
        py_module = importlib.import_module(contract.module)
        original = getattr(py_module, contract.function)

        @wraps(original)
        def wrapped(*args, __orig=original, __contract=contract, **kwargs):
            value = kwargs.pop(__contract.kwarg_name, __contract.default_value)
            # A function-local reference literal is expressed in current units.
            a = inverse_length_ratio()
            av = torch.as_tensor(a)
            current = value * float(av.pow(-__contract.exponent).item())
            kwargs[__contract.kwarg_name] = current
            return __orig(*args, **kwargs)

        setattr(py_module, contract.function, wrapped)
        installed.restorers.append(
            lambda m=py_module, n=contract.function, f=original: setattr(m, n, f)
        )

    for contract in plan.scalar_attribute_contracts:
        module = _resolve_module(root, contract.module_path)
        if not hasattr(module, contract.attribute):
            raise AttributeError(f"{contract.name}: module has no attribute {contract.attribute!r}")
        if not hasattr(module, contract.method_name):
            raise AttributeError(f"{contract.name}: module has no method {contract.method_name!r}")
        reference_value = getattr(module, contract.attribute)
        if torch.is_tensor(reference_value):
            if reference_value.numel() != 1:
                raise TypeError(f"{contract.name}: scalar attribute tensor must have one element")
            if not reference_value.dtype.is_floating_point:
                raise TypeError(
                    f"{contract.name}: dimensionful scalar attribute tensor must use floating dtype, "
                    f"got {reference_value.dtype}"
                )
        elif not isinstance(reference_value, float):
            raise TypeError(
                f"{contract.name}: dimensionful scalar attribute must be float or floating 0-D tensor, "
                f"got {type(reference_value)!r}"
            )
        original_method = getattr(module, contract.method_name)

        def make_scalar_carrier_forward(c: ScalarAttributeContract, original: Callable, reference, target: nn.Module):
            @wraps(original)
            def wrapped(*args, **kwargs):
                a = inverse_length_ratio()
                if torch.is_tensor(reference):
                    av = torch.as_tensor(a, dtype=reference.dtype, device=reference.device)
                    current = reference * av.pow(-int(c.exponent))
                else:
                    current = reference * (float(a) ** (-int(c.exponent)))
                prior = getattr(target, c.attribute)
                setattr(target, c.attribute, current)
                try:
                    return original(*args, **kwargs)
                finally:
                    setattr(target, c.attribute, prior)

            return wrapped

        setattr(
            module,
            contract.method_name,
            make_scalar_carrier_forward(contract, original_method, reference_value, module),
        )
        installed.restorers.append(
            lambda m=module, n=contract.method_name, f=original_method: setattr(m, n, f)
        )

    return installed


def synthesize_plan(
    contracts: Iterable[ModuleContract],
    literal_contracts: Iterable[FunctionLiteralContract] = (),
    *,
    scalar_attribute_contracts: Iterable[ScalarAttributeContract] = (),
    source: str = "semantic_contract",
) -> RepairPlan:
    """Compile sparse physical contracts into only the nontrivial conversions."""
    modules = []
    for c in contracts:
        in_ports = tuple(
            TensorPort(
                rules=tuple(r for r in p.rules if r.exponent != 0),
                arg_index=p.arg_index,
                kwarg_name=p.kwarg_name,
            )
            for p in c.input_ports
        )
        in_ports = tuple(p for p in in_ports if p.rules)
        out_rules = tuple(r for r in c.output_rules if r.exponent != 0)
        attrs = tuple(r for r in c.output_attributes if r.exponent != 0)
        paths = tuple(r for r in c.output_paths if r.exponent != 0)
        if in_ports or out_rules or attrs or paths:
            modules.append(ModuleContract(
                name=c.name,
                module_path=c.module_path,
                method_name=c.method_name,
                input_ports=in_ports,
                output_rules=out_rules,
                output_attributes=attrs,
                output_paths=paths,
                trace_nodes=c.trace_nodes,
                repair_group=c.repair_group,
            ))
    literals = tuple(c for c in literal_contracts if c.exponent != 0)
    scalar_attributes = tuple(c for c in scalar_attribute_contracts if c.exponent != 0)
    return RepairPlan(
        tuple(modules),
        literals,
        source=source,
        scalar_attribute_contracts=scalar_attributes,
    )


def select_contracts_for_first_leak(
    first_leak_node: str,
    contracts: Iterable[ModuleContract],
) -> tuple[ModuleContract, ...]:
    """Select contracts whose declared trace region contains the detected leak."""
    contracts = tuple(contracts)
    seeds = tuple(c for c in contracts if first_leak_node in c.trace_nodes)
    if not seeds:
        raise KeyError(f"no semantic contract covers first leak node {first_leak_node!r}")
    groups = {c.repair_group for c in seeds if c.repair_group}
    if not groups:
        return seeds
    # One learned interface may require paired pre/post conversions on separate
    # submodules. A detected trace node selects that whole repair group.
    return tuple(c for c in contracts if c.repair_group in groups)


def select_contracts_for_groups(
    groups: Iterable[str],
    contracts: Iterable[ModuleContract],
) -> tuple[ModuleContract, ...]:
    """Select all module contracts belonging to named repair groups.

    Contract declaration order is preserved so generated plans are stable.
    Unknown group names are rejected rather than silently yielding a partial
    repair.
    """
    requested = tuple(dict.fromkeys(str(g) for g in groups if str(g)))
    if not requested:
        return ()
    contracts = tuple(contracts)
    available = {c.repair_group for c in contracts if c.repair_group}
    missing = [g for g in requested if g not in available]
    if missing:
        raise KeyError(f"unknown repair groups: {missing}")
    wanted = set(requested)
    return tuple(c for c in contracts if c.repair_group in wanted)

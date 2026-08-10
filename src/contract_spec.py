"""Declarative physical-contract specification compiler.

A contract spec separates model adaptation data from executable repair logic.
JSON declares:

* symbolic ``L^k`` type relations;
* released-module paths / method names;
* typed input channels, tensor outputs, structured output attributes/paths;
* dimensionful Python literals;
* optional integer locations derived from model attributes.

The compiler resolves the physical type graph conservatively, resolves dynamic
integer expressions against the supplied frozen model, and emits the same
``ModuleContract`` / ``FunctionLiteralContract`` objects consumed by UnitTrace
and UnitRepair.  No repair factor is stored in the JSON file.

This is intentionally not arbitrary source-code semantic inference: a model
adapter still declares which interface/path is physically meaningful.  The
benefit is that those declarations are auditable data rather than model-specific
repair Python, while exponent derivation and conversion synthesis remain generic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .physical_type_graph import PhysicalTypeGraph
from .unit_repair import (
    AttributeRule,
    ChannelRule,
    FunctionLiteralContract,
    ModuleContract,
    OutputPathRule,
    ScalarAttributeContract,
    TensorPort,
)


@dataclass(frozen=True)
class CompiledContractSpec:
    name: str
    source: str
    derived_exponents: Mapping[str, int]
    module_contracts: tuple[ModuleContract, ...]
    literal_contracts: tuple[FunctionLiteralContract, ...]
    scalar_attribute_contracts: tuple[ScalarAttributeContract, ...] = ()


def _read_spec(spec: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(spec, Mapping):
        return dict(spec), "<mapping>"
    path = Path(spec)
    return json.loads(path.read_text()), str(path)


def _build_type_graph(type_spec: Mapping[str, Any]) -> PhysicalTypeGraph:
    graph = PhysicalTypeGraph()
    for name, exponent in type_spec.get("anchors", {}).items():
        graph.anchor(str(name), int(exponent), label=f"spec anchor:{name}")

    for index, raw in enumerate(type_spec.get("constraints", [])):
        item = dict(raw)
        op = str(item.pop("op"))
        label = str(item.pop("label", f"spec constraint {index}:{op}"))
        if op == "equal":
            graph.equal(item["a"], item["b"], label=label)
        elif op == "add":
            graph.add(item["out"], item["a"], item["b"], label=label)
        elif op == "multiply":
            graph.multiply(item["out"], item["a"], item["b"], label=label)
        elif op == "divide":
            graph.divide(item["out"], item["numerator"], item["denominator"], label=label)
        elif op == "inverse":
            graph.inverse(item["out"], item["x"], label=label)
        elif op == "power":
            graph.power(item["out"], item["x"], int(item["power"]), label=label)
        else:
            raise ValueError(f"unsupported physical type operation {op!r}")
    return graph


def _derive_types(type_spec: Mapping[str, Any], *, spec_name: str) -> dict[str, int]:
    result = _build_type_graph(type_spec).solve()
    if not result.consistent:
        raise ValueError(f"{spec_name}: contradictory physical type graph: {result.contradictions}")
    if not result.fully_resolved:
        unresolved = sorted(k for k, v in result.exponents.items() if v is None)
        raise ValueError(f"{spec_name}: unresolved physical types: {unresolved}")
    return {name: int(value) for name, value in result.exponents.items() if value is not None}


def _resolve_attr(root: Any, path: str) -> Any:
    node = root
    for piece in str(path).split("."):
        if not piece:
            raise ValueError(f"invalid empty attribute component in {path!r}")
        node = getattr(node, piece)
    return node


def _resolve_int(value: Any, model: Any, *, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{field}: bool is not a valid integer expression")
    if isinstance(value, int):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"{field}: expected int/null/expression mapping, got {type(value)!r}")
    if "model_attr" not in value:
        raise ValueError(f"{field}: integer expression requires 'model_attr'")
    if model is None:
        raise ValueError(f"{field}: resolving model_attr requires a model instance")
    base = int(_resolve_attr(model, str(value["model_attr"])))
    return base * int(value.get("multiplier", 1)) + int(value.get("offset", 0))


def _type_exponent(name: str, types: Mapping[str, int], *, field: str) -> int:
    try:
        return int(types[str(name)])
    except KeyError as exc:
        raise KeyError(f"{field}: unknown physical type {name!r}") from exc


def _channel_rule(raw: Mapping[str, Any], types: Mapping[str, int], model: Any, *, field: str) -> ChannelRule:
    return ChannelRule(
        exponent=_type_exponent(raw["type"], types, field=f"{field}.type"),
        start=_resolve_int(raw.get("start"), model, field=f"{field}.start"),
        stop=_resolve_int(raw.get("stop"), model, field=f"{field}.stop"),
        channel_dim=int(raw.get("channel_dim", 1)),
        label=str(raw.get("label", "")),
    )


def derive_contract_spec_types(
    spec: str | Path | Mapping[str, Any],
) -> dict[str, int]:
    """Resolve only the symbolic physical types from a declarative spec."""
    raw, source = _read_spec(spec)
    name = str(raw.get("name", Path(source).stem if source != "<mapping>" else "contract_spec"))
    return _derive_types(raw.get("physical_types", {}), spec_name=name)


def compile_contract_spec(
    spec: str | Path | Mapping[str, Any],
    *,
    model: Any = None,
) -> CompiledContractSpec:
    raw, source = _read_spec(spec)
    name = str(raw.get("name", Path(source).stem if source != "<mapping>" else "contract_spec"))
    types = _derive_types(raw.get("physical_types", {}), spec_name=name)

    modules: list[ModuleContract] = []
    for ci, item in enumerate(raw.get("module_contracts", [])):
        c = dict(item)
        inputs: list[TensorPort] = []
        for pi, p in enumerate(c.get("input_ports", [])):
            rules = tuple(
                _channel_rule(rule, types, model, field=f"module[{ci}].input[{pi}].rule[{ri}]")
                for ri, rule in enumerate(p.get("rules", []))
            )
            inputs.append(TensorPort(
                rules=rules,
                arg_index=None if "arg_index" not in p else int(p["arg_index"]),
                kwarg_name=p.get("kwarg_name"),
            ))

        output_rules = tuple(
            _channel_rule(rule, types, model, field=f"module[{ci}].output_rule[{ri}]")
            for ri, rule in enumerate(c.get("output_rules", []))
        )
        output_attributes = tuple(
            AttributeRule(
                attribute=str(rule["attribute"]),
                exponent=_type_exponent(rule["type"], types, field=f"module[{ci}].output_attribute[{ri}].type"),
                required=bool(rule.get("required", True)),
            )
            for ri, rule in enumerate(c.get("output_attributes", []))
        )
        output_paths = tuple(
            OutputPathRule(
                path=tuple(rule["path"]),
                exponent=_type_exponent(rule["type"], types, field=f"module[{ci}].output_path[{ri}].type"),
                required=bool(rule.get("required", True)),
                label=str(rule.get("label", "")),
            )
            for ri, rule in enumerate(c.get("output_paths", []))
        )
        modules.append(ModuleContract(
            name=str(c["name"]),
            module_path=str(c["module_path"]),
            method_name=str(c.get("method_name", "forward")),
            input_ports=tuple(inputs),
            output_rules=output_rules,
            output_attributes=output_attributes,
            output_paths=output_paths,
            trace_nodes=tuple(str(x) for x in c.get("trace_nodes", [])),
            repair_group=str(c.get("repair_group", "")),
        ))

    literals = tuple(
        FunctionLiteralContract(
            name=str(c["name"]),
            module=str(c["module"]),
            function=str(c["function"]),
            kwarg_name=str(c["kwarg_name"]),
            exponent=_type_exponent(c["type"], types, field=f"literal[{i}].type"),
            default_value=float(c["default_value"]),
            trace_nodes=tuple(str(x) for x in c.get("trace_nodes", [])),
        )
        for i, c in enumerate(raw.get("literal_contracts", []))
    )
    scalar_attributes = tuple(
        ScalarAttributeContract(
            name=str(c["name"]),
            module_path=str(c.get("module_path", "")),
            attribute=str(c["attribute"]),
            exponent=_type_exponent(c["type"], types, field=f"scalar_attribute[{i}].type"),
            method_name=str(c.get("method_name", "forward")),
            trace_nodes=tuple(str(x) for x in c.get("trace_nodes", [])),
            repair_group=str(c.get("repair_group", "")),
        )
        for i, c in enumerate(raw.get("scalar_attribute_contracts", []))
    )

    return CompiledContractSpec(
        name=name,
        source=source,
        derived_exponents=types,
        module_contracts=tuple(modules),
        literal_contracts=literals,
        scalar_attribute_contracts=scalar_attributes,
    )

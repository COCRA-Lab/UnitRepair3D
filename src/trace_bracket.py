"""Counterexample-guided bracketing of complete frozen learned interfaces.

A typed output can fail a physical transformation law even when a typed input
upstream transforms correctly: an arbitrary frozen learned map need not be
homogeneous.  Repairing only the output can therefore be incomplete, while
repairing only the input can move the counterexample elsewhere.

This module turns an execution-ordered typed trace into an *atomic interface
proposal*: take the first failing typed output and bracket it with the nearest
preceding reliable dimensionful typed input.  The semantic contracts attached
to those endpoints are proposed together.

The rule deliberately ignores ``repair_group`` labels and does not infer the
physical exponents or semantic locations themselves.  Missing/ambiguous trace
structure fails closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class TraceEndpoint:
    execution_index: int
    key: str
    contract_name: str
    module_path: str
    side: str
    semantic_exponent: int
    best_fit_exponent: int
    semantic_gap: float
    failed: bool

    @classmethod
    def from_mapping(cls, row: Mapping) -> "TraceEndpoint":
        return cls(
            execution_index=int(row["execution_index"]),
            key=str(row["key"]),
            contract_name=str(row["contract_name"]),
            module_path=str(row["module_path"]),
            side=str(row["side"]),
            semantic_exponent=int(row["semantic_exponent"]),
            best_fit_exponent=int(row["best_fit_exponent"]),
            semantic_gap=float(row["semantic_gap"]),
            failed=bool(row["failed"]),
        )

    @property
    def is_input(self) -> bool:
        return self.side.startswith("input")

    @property
    def is_output(self) -> bool:
        return self.side.startswith("output")


@dataclass(frozen=True)
class TraceBracketProposal:
    """A complete-interface hypothesis generated from one typed counterexample."""

    first_failure: TraceEndpoint
    upstream_inputs: tuple[TraceEndpoint, ...]
    contract_names: tuple[str, ...]

    def to_dict(self) -> dict:
        def endpoint(x: TraceEndpoint) -> dict:
            return {
                "execution_index": x.execution_index,
                "key": x.key,
                "contract_name": x.contract_name,
                "module_path": x.module_path,
                "side": x.side,
                "semantic_exponent": x.semantic_exponent,
                "best_fit_exponent": x.best_fit_exponent,
                "semantic_gap": x.semantic_gap,
                "failed": x.failed,
            }

        return {
            "first_failure": endpoint(self.first_failure),
            "nearest_upstream_execution_index": self.upstream_inputs[0].execution_index,
            "nearest_upstream_inputs": [endpoint(x) for x in self.upstream_inputs],
            "bracket_contract_names": list(self.contract_names),
        }


def propose_trace_bracket(rows: Sequence[Mapping] | Iterable[Mapping]) -> TraceBracketProposal:
    """Generate one atomic physical-interface bracket from a typed execution trace.

    Selection is structural and fail-closed:

    1. choose the earliest failed endpoint in execution order;
    2. require that counterexample to be an output endpoint;
    3. among earlier endpoints, find the latest execution index containing a
       reliable (non-failing), dimensionful, typed input;
    4. bracket all reliable dimensionful inputs at that same execution index
       with the failing output contract.

    Including all inputs tied at the nearest index avoids silently selecting one
    argument when a frozen interface consumes multiple physical carriers at the
    same call boundary.
    """

    endpoints = tuple(TraceEndpoint.from_mapping(row) for row in rows)
    if not endpoints:
        raise ValueError("cannot bracket an empty typed trace")
    failures = tuple(x for x in endpoints if x.failed)
    if not failures:
        raise ValueError("typed trace is already closed; no counterexample to bracket")
    first_index = min(x.execution_index for x in failures)
    first_at_index = tuple(x for x in failures if x.execution_index == first_index)
    if len(first_at_index) != 1:
        raise ValueError(
            "first failing execution index is ambiguous across multiple typed endpoints"
        )
    first = first_at_index[0]
    if not first.is_output:
        raise ValueError(
            f"first typed counterexample must be an output endpoint, got {first.side!r}"
        )

    inputs = tuple(
        x
        for x in endpoints
        if x.execution_index < first.execution_index
        and x.is_input
        and x.semantic_exponent != 0
        and not x.failed
    )
    if not inputs:
        raise ValueError(
            f"no reliable dimensionful typed input precedes counterexample {first.key!r}"
        )
    nearest_index = max(x.execution_index for x in inputs)
    nearest = tuple(x for x in inputs if x.execution_index == nearest_index)
    names = tuple(sorted({x.contract_name for x in nearest} | {first.contract_name}))
    return TraceBracketProposal(first, nearest, names)


def extend_contract_set(
    current: Iterable[str], proposal: TraceBracketProposal
) -> tuple[str, ...]:
    """Return a sorted strict superset or fail if the proposal makes no progress."""

    before = frozenset(str(x) for x in current)
    after = before | frozenset(proposal.contract_names)
    if after == before:
        raise ValueError("trace-bracket proposal adds no new semantic contract")
    return tuple(sorted(after))

"""Fail-closed symbolic propagation of physical length exponents.

UnitRepair represents a physical quantity by an integer exponent ``k`` in
``L^k``.  This module reduces the amount of hand-written exponent annotation by
solving the small linear type constraints induced by ordinary geometric
operators:

* equality / addition: all operands have the same exponent;
* multiplication: ``k_out = k_a + k_b``;
* division: ``k_out = k_num - k_den``;
* inverse: ``k_out = -k_in``;
* integer power: ``k_out = p * k_in``.

The solver is deliberately conservative.  It propagates a value only when one
unknown remains in a constraint.  Unanchored components stay unresolved and
contradictions are reported rather than guessed through.  This is an executable
constraint layer, not a claim to infer semantics from arbitrary Python source.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Mapping


@dataclass(frozen=True)
class TypeConstraint:
    """Linear integer equation ``sum(coeff[var] * k_var) = rhs``."""

    coefficients: tuple[tuple[str, int], ...]
    rhs: int = 0
    label: str = ""

    def as_dict(self) -> dict[str, int]:
        return dict(self.coefficients)


@dataclass(frozen=True)
class TypeSolveResult:
    exponents: Mapping[str, int | None]
    contradictions: tuple[str, ...]
    inference_log: tuple[str, ...]

    @property
    def consistent(self) -> bool:
        return not self.contradictions

    @property
    def fully_resolved(self) -> bool:
        return self.consistent and all(v is not None for v in self.exponents.values())

    def require(self, name: str) -> int:
        value = self.exponents.get(name)
        if value is None:
            raise ValueError(f"physical type {name!r} is unresolved")
        return int(value)


class PhysicalTypeGraph:
    """Small integer constraint system for ``L^k`` physical types."""

    def __init__(self) -> None:
        self._variables: set[str] = set()
        self._anchors: dict[str, int] = {}
        self._constraints: list[TypeConstraint] = []
        self._construction_errors: list[str] = []

    def variable(self, name: str) -> str:
        name = str(name).strip()
        if not name:
            raise ValueError("physical type variable name must be non-empty")
        self._variables.add(name)
        return name

    def anchor(self, name: str, exponent: int, *, label: str = "") -> None:
        name = self.variable(name)
        exponent = int(exponent)
        if name in self._anchors and self._anchors[name] != exponent:
            self._construction_errors.append(
                f"conflicting anchors for {name}: L^{self._anchors[name]} vs L^{exponent}"
            )
        else:
            self._anchors[name] = exponent
        self._constraints.append(self._constraint({name: 1}, exponent, label or f"anchor:{name}"))

    def constrain(self, coefficients: Mapping[str, int], rhs: int = 0, *, label: str = "") -> None:
        self._constraints.append(self._constraint(coefficients, rhs, label))

    def equal(self, a: str, b: str, *, label: str = "") -> None:
        self.constrain({a: 1, b: -1}, 0, label=label or f"equal:{a}={b}")

    def add(self, out: str, a: str, b: str, *, label: str = "") -> None:
        # Physical addition is legal only when both inputs and output share a type.
        base = label or f"add:{out}={a}+{b}"
        self.equal(out, a, label=base + ":out=a")
        self.equal(out, b, label=base + ":out=b")

    def multiply(self, out: str, a: str, b: str, *, label: str = "") -> None:
        self.constrain({out: 1, a: -1, b: -1}, 0, label=label or f"mul:{out}={a}*{b}")

    def divide(self, out: str, numerator: str, denominator: str, *, label: str = "") -> None:
        self.constrain(
            {out: 1, numerator: -1, denominator: 1},
            0,
            label=label or f"div:{out}={numerator}/{denominator}",
        )

    def inverse(self, out: str, x: str, *, label: str = "") -> None:
        self.constrain({out: 1, x: 1}, 0, label=label or f"inverse:{out}=1/{x}")

    def power(self, out: str, x: str, power: int, *, label: str = "") -> None:
        self.constrain({out: 1, x: -int(power)}, 0, label=label or f"power:{out}={x}^{power}")

    def _constraint(self, coefficients: Mapping[str, int], rhs: int, label: str) -> TypeConstraint:
        merged: dict[str, int] = {}
        for raw_name, raw_coeff in coefficients.items():
            name = self.variable(raw_name)
            coeff = int(raw_coeff)
            if coeff:
                merged[name] = merged.get(name, 0) + coeff
        merged = {k: v for k, v in merged.items() if v}
        if not merged:
            raise ValueError("physical type constraint must contain a nonzero coefficient")
        # Normalize a common integer factor so diagnostics stay deterministic.
        common = 0
        for coeff in merged.values():
            common = gcd(common, abs(coeff))
        common = gcd(common, abs(int(rhs)))
        if common > 1:
            merged = {k: v // common for k, v in merged.items()}
            rhs = int(rhs) // common
        return TypeConstraint(tuple(sorted(merged.items())), int(rhs), str(label))

    def solve(self) -> TypeSolveResult:
        values: dict[str, int | None] = {name: None for name in sorted(self._variables)}
        contradictions = list(self._construction_errors)
        inference_log: list[str] = []
        for name, exponent in self._anchors.items():
            values[name] = exponent

        changed = True
        while changed:
            changed = False
            for constraint in self._constraints:
                coeffs = constraint.as_dict()
                unknown = [name for name in coeffs if values[name] is None]
                known_sum = sum(coeff * int(values[name]) for name, coeff in coeffs.items() if values[name] is not None)
                if not unknown:
                    if known_sum != constraint.rhs:
                        msg = (
                            f"{constraint.label or 'constraint'} violated: "
                            f"lhs={known_sum}, rhs={constraint.rhs}"
                        )
                        if msg not in contradictions:
                            contradictions.append(msg)
                    continue
                if len(unknown) != 1:
                    continue
                name = unknown[0]
                coeff = coeffs[name]
                residual = constraint.rhs - known_sum
                if residual % coeff != 0:
                    msg = (
                        f"{constraint.label or 'constraint'} has non-integer solution for {name}: "
                        f"{residual}/{coeff}"
                    )
                    if msg not in contradictions:
                        contradictions.append(msg)
                    continue
                inferred = residual // coeff
                current = values[name]
                if current is None:
                    values[name] = inferred
                    inference_log.append(
                        f"{name}=L^{inferred} from {constraint.label or constraint.coefficients}"
                    )
                    changed = True
                elif current != inferred:
                    msg = (
                        f"{constraint.label or 'constraint'} conflicts on {name}: "
                        f"L^{current} vs L^{inferred}"
                    )
                    if msg not in contradictions:
                        contradictions.append(msg)

        # One final validation catches equations that became fully known on the
        # last propagation pass.
        for constraint in self._constraints:
            coeffs = constraint.as_dict()
            if all(values[name] is not None for name in coeffs):
                lhs = sum(coeff * int(values[name]) for name, coeff in coeffs.items())
                if lhs != constraint.rhs:
                    msg = f"{constraint.label or 'constraint'} violated: lhs={lhs}, rhs={constraint.rhs}"
                    if msg not in contradictions:
                        contradictions.append(msg)

        return TypeSolveResult(values, tuple(contradictions), tuple(inference_log))

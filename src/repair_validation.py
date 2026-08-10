"""Independent acceptance certificates for UnitRepair candidates.

Typed re-audit is necessary but not sufficient when semantic contracts may be
misspecified: a wrong declared exponent can be made self-consistent by wrapping
an interface with the same wrong exponent.  Candidate repairs therefore need an
independent observable boundary law (for example RGB invariance or L^1 Gaussian
means) in addition to native identity and typed closure.

This module deliberately does not know any reconstruction architecture.  Model
runners provide the boolean proof obligations and this module turns them into a
machine-readable accept/reject certificate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Iterable, Mapping


@dataclass(frozen=True)
class BoundaryLawCheck:
    """One independently measured physical law at a model-observable boundary."""

    name: str
    passed: bool
    value: float | None = None
    threshold: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class RepairValidationCertificate:
    """Fail-closed certificate for one compiled repair candidate."""

    native_identity: bool
    typed_closure: bool
    boundary_checks: tuple[BoundaryLawCheck, ...]
    accepted: bool
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "native_identity": self.native_identity,
            "typed_closure": self.typed_closure,
            "boundary_checks": [asdict(x) for x in self.boundary_checks],
            "accepted": self.accepted,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class HypothesisSelection:
    """Unique fail-closed selection among candidate semantic contracts."""

    accepted_labels: tuple[str, ...]
    unique: bool
    selected_label: str | None

    def to_dict(self) -> dict:
        return {
            "accepted_labels": list(self.accepted_labels),
            "unique": self.unique,
            "selected_label": self.selected_label,
        }


@dataclass(frozen=True)
class ClosureSelection:
    """Fail-closed selection of an inclusion-minimal accepted repair closure.

    A closure is a set of already-typed interface/group identifiers.  This class
    deliberately says nothing about how those identifiers were proposed; it only
    reasons over independently certified candidate sets.
    """

    accepted_closures: tuple[tuple[str, ...], ...]
    minimal_closures: tuple[tuple[str, ...], ...]
    unique_minimal: bool
    selected_closure: tuple[str, ...] | None

    def to_dict(self) -> dict:
        return {
            "accepted_closures": [list(x) for x in self.accepted_closures],
            "minimal_closures": [list(x) for x in self.minimal_closures],
            "unique_minimal": self.unique_minimal,
            "selected_closure": None if self.selected_closure is None else list(self.selected_closure),
        }


def enumerate_group_subsets(
    groups: Iterable[str], *, include_empty: bool = True
) -> tuple[tuple[str, ...], ...]:
    """Enumerate candidate closure subsets deterministically.

    Group generation remains a model-facing responsibility.  Given a finite
    candidate list, the generic search space is all subsets in increasing
    cardinality while preserving the supplied group order. Duplicate identifiers
    are rejected rather than silently merged.
    """

    items = tuple(str(x) for x in groups)
    if len(set(items)) != len(items):
        raise ValueError("repair-group identifiers must be unique")
    start = 0 if include_empty else 1
    return tuple(
        tuple(subset)
        for size in range(start, len(items) + 1)
        for subset in combinations(items, size)
    )


def select_minimal_closure(
    certificates: Mapping[object, RepairValidationCertificate],
) -> ClosureSelection:
    """Choose a repair closure only when one accepted set is inclusion-minimal.

    Mapping keys may be any iterable of group identifiers (typically tuples or
    frozensets). Zero accepted closures and multiple incomparable minimal
    closures both fail closed. Accepted supersets do not create ambiguity when a
    unique smaller accepted closure exists.
    """

    normalized: dict[frozenset[str], RepairValidationCertificate] = {}
    for key, cert in certificates.items():
        try:
            closure = frozenset(str(x) for x in key)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError("closure-certificate keys must be iterable group identifiers") from exc
        if closure in normalized:
            raise ValueError(f"duplicate normalized closure: {sorted(closure)}")
        normalized[closure] = cert

    accepted_sets = [closure for closure, cert in normalized.items() if cert.accepted]
    minimal_sets = [
        closure
        for closure in accepted_sets
        if not any(other < closure for other in accepted_sets)
    ]

    def canonical(closure: frozenset[str]) -> tuple[str, ...]:
        return tuple(sorted(closure))

    accepted = tuple(sorted((canonical(x) for x in accepted_sets), key=lambda x: (len(x), x)))
    minimal = tuple(sorted((canonical(x) for x in minimal_sets), key=lambda x: (len(x), x)))
    unique = len(minimal) == 1
    return ClosureSelection(
        accepted_closures=accepted,
        minimal_closures=minimal,
        unique_minimal=unique,
        selected_closure=minimal[0] if unique else None,
    )


def select_unique_hypothesis(
    certificates: Mapping[str, RepairValidationCertificate],
) -> HypothesisSelection:
    """Select a semantic hypothesis only when exactly one certificate passes.

    Zero accepted hypotheses means the candidate search space is insufficient;
    multiple accepted hypotheses mean the observable boundary laws do not
    identify the type. Both outcomes deliberately fail closed.
    """

    accepted = tuple(str(label) for label, cert in certificates.items() if cert.accepted)
    return HypothesisSelection(
        accepted_labels=accepted,
        unique=len(accepted) == 1,
        selected_label=accepted[0] if len(accepted) == 1 else None,
    )


def certify_repair_candidate(
    *,
    native_identity: bool,
    typed_closure: bool,
    boundary_checks: Iterable[BoundaryLawCheck],
) -> RepairValidationCertificate:
    """Accept only if all independent proof obligations pass.

    The policy is intentionally fail-closed.  An empty boundary-check set is not
    accepted because it cannot detect a self-consistent but semantically wrong
    contract.
    """

    checks = tuple(boundary_checks)
    reasons: list[str] = []
    if not native_identity:
        reasons.append("native_identity_failed")
    if not typed_closure:
        reasons.append("typed_reaudit_failed")
    if not checks:
        reasons.append("no_independent_boundary_law")
    for check in checks:
        if not check.passed:
            reasons.append(f"boundary_law_failed:{check.name}")
    return RepairValidationCertificate(
        native_identity=bool(native_identity),
        typed_closure=bool(typed_closure),
        boundary_checks=checks,
        accepted=not reasons,
        rejection_reasons=tuple(reasons),
    )

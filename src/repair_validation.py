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

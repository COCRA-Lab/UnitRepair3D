from src.repair_validation import (
    BoundaryLawCheck,
    certify_repair_candidate,
    enumerate_group_subsets,
    select_minimal_closure,
    select_unique_hypothesis,
)


def test_certificate_accepts_only_complete_evidence():
    cert = certify_repair_candidate(
        native_identity=True,
        typed_closure=True,
        boundary_checks=(BoundaryLawCheck("rgb_invariance", True, 1e-7, 1e-5),),
    )
    assert cert.accepted
    assert cert.rejection_reasons == ()


def test_certificate_rejects_empty_boundary_checks():
    cert = certify_repair_candidate(
        native_identity=True,
        typed_closure=True,
        boundary_checks=(),
    )
    assert not cert.accepted
    assert "no_independent_boundary_law" in cert.rejection_reasons


def test_certificate_rejects_semantically_self_consistent_wrong_repair():
    cert = certify_repair_candidate(
        native_identity=True,
        typed_closure=True,
        boundary_checks=(BoundaryLawCheck("rgb_invariance", False, 0.08, 1e-5),),
    )
    assert not cert.accepted
    assert cert.rejection_reasons == ("boundary_law_failed:rgb_invariance",)


def test_hypothesis_selection_requires_exactly_one_accepted_candidate():
    good = certify_repair_candidate(
        native_identity=True,
        typed_closure=True,
        boundary_checks=(BoundaryLawCheck("rgb", True),),
    )
    bad = certify_repair_candidate(
        native_identity=True,
        typed_closure=True,
        boundary_checks=(BoundaryLawCheck("rgb", False),),
    )
    unique = select_unique_hypothesis({"L0": bad, "L1": good, "L2": bad})
    assert unique.unique
    assert unique.selected_label == "L1"
    assert unique.accepted_labels == ("L1",)

    ambiguous = select_unique_hypothesis({"L0": good, "L1": good})
    assert not ambiguous.unique
    assert ambiguous.selected_label is None

    none = select_unique_hypothesis({"L0": bad, "L1": bad})
    assert not none.unique
    assert none.selected_label is None


def test_group_subset_enumeration_is_deterministic_and_rejects_duplicates():
    assert enumerate_group_subsets(("a", "b", "c")) == (
        (),
        ("a",),
        ("b",),
        ("c",),
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
        ("a", "b", "c"),
    )
    assert enumerate_group_subsets(("a", "b"), include_empty=False) == (
        ("a",), ("b",), ("a", "b")
    )
    try:
        enumerate_group_subsets(("a", "a"))
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("duplicate repair-group IDs must fail closed")


def test_minimal_closure_selection_is_inclusion_based_and_fail_closed():
    good = certify_repair_candidate(
        native_identity=True,
        typed_closure=True,
        boundary_checks=(BoundaryLawCheck("rgb", True),),
    )
    bad = certify_repair_candidate(
        native_identity=True,
        typed_closure=False,
        boundary_checks=(BoundaryLawCheck("rgb", False),),
    )

    # A larger accepted superset does not create ambiguity when one smaller
    # accepted closure is inclusion-minimal.
    selected = select_minimal_closure({
        (): bad,
        ("a",): good,
        ("b",): bad,
        ("a", "b"): good,
    })
    assert selected.unique_minimal
    assert selected.selected_closure == ("a",)
    assert selected.accepted_closures == (("a",), ("a", "b"))
    assert selected.minimal_closures == (("a",),)

    ambiguous = select_minimal_closure({
        ("a",): good,
        ("b",): good,
        ("a", "b"): good,
    })
    assert not ambiguous.unique_minimal
    assert ambiguous.selected_closure is None
    assert ambiguous.minimal_closures == (("a",), ("b",))

    none = select_minimal_closure({("a",): bad, ("b",): bad})
    assert not none.unique_minimal
    assert none.selected_closure is None
    assert none.accepted_closures == ()


def test_certificate_accumulates_rejection_reasons():
    cert = certify_repair_candidate(
        native_identity=False,
        typed_closure=False,
        boundary_checks=(BoundaryLawCheck("means_L1", False),),
    )
    assert not cert.accepted
    assert cert.rejection_reasons == (
        "native_identity_failed",
        "typed_reaudit_failed",
        "boundary_law_failed:means_L1",
    )

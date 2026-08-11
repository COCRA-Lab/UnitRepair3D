from __future__ import annotations

import pytest

from src.trace_bracket import extend_contract_set, propose_trace_bracket


def row(i, *, key, contract, side, k, best, gap=0.0, failed=False, module="m"):
    return {
        "execution_index": i,
        "key": key,
        "contract_name": contract,
        "module_path": module,
        "side": side,
        "semantic_exponent": k,
        "best_fit_exponent": best,
        "semantic_gap": gap,
        "failed": failed,
    }


def test_same_module_input_output_counterexample_forms_one_contract_bracket():
    rows = [
        row(0, key="up.in", contract="upsampler", side="input:kw:depth", k=-1, best=-1),
        row(1, key="up.out", contract="upsampler", side="output", k=-1, best=0, gap=1.2, failed=True),
        row(2, key="later.in", contract="later", side="input:arg0", k=1, best=1),
    ]
    p = propose_trace_bracket(rows)
    assert p.contract_names == ("upsampler",)
    assert p.first_failure.key == "up.out"
    assert p.upstream_inputs[0].key == "up.in"
    assert extend_contract_set((), p) == ("upsampler",)


def test_cross_module_bracket_pairs_nearest_input_with_failing_output():
    rows = [
        row(0, key="old.in", contract="old", side="input:arg0", k=-1, best=-1),
        row(1, key="old.out", contract="old", side="output", k=-1, best=-1),
        row(2, key="reg.depth", contract="regressor-input", side="input:arg0", k=1, best=1, module="reg"),
        row(3, key="adapter.cov", contract="size-output", side="output.covariances", k=2, best=1, gap=0.8, failed=True, module="adapter"),
    ]
    p = propose_trace_bracket(rows)
    assert p.contract_names == ("regressor-input", "size-output")
    assert p.upstream_inputs[0].execution_index == 2
    assert extend_contract_set(("old",), p) == (
        "old",
        "regressor-input",
        "size-output",
    )


def test_multiple_physical_inputs_at_same_call_are_grouped_together():
    rows = [
        row(0, key="a", contract="in-a", side="input:arg0", k=1, best=1),
        row(0, key="b", contract="in-b", side="input:arg1", k=-1, best=-1),
        row(1, key="out", contract="out", side="output", k=1, best=0, failed=True),
    ]
    p = propose_trace_bracket(rows)
    assert p.contract_names == ("in-a", "in-b", "out")


def test_bracket_fails_closed_on_empty_closed_input_failure_or_ambiguity():
    with pytest.raises(ValueError):
        propose_trace_bracket([])
    with pytest.raises(ValueError):
        propose_trace_bracket([
            row(0, key="x", contract="x", side="input:arg0", k=1, best=1),
            row(1, key="y", contract="y", side="output", k=1, best=1),
        ])
    with pytest.raises(ValueError):
        propose_trace_bracket([
            row(0, key="x", contract="x", side="input:arg0", k=1, best=0, failed=True),
        ])
    with pytest.raises(ValueError):
        propose_trace_bracket([
            row(0, key="x", contract="x", side="input:arg0", k=1, best=1),
            row(1, key="y1", contract="y1", side="output", k=1, best=0, failed=True),
            row(1, key="y2", contract="y2", side="output", k=2, best=0, failed=True),
        ])


def test_extend_contract_set_fails_when_bracket_adds_nothing():
    p = propose_trace_bracket([
        row(0, key="in", contract="same", side="input:arg0", k=1, best=1),
        row(1, key="out", contract="same", side="output", k=1, best=0, failed=True),
    ])
    with pytest.raises(ValueError):
        extend_contract_set(("same",), p)

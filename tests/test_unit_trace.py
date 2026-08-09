import torch

from src.unit_trace import expected_exponent_gap, fit_length_exponent


def test_recovers_exact_length_exponents():
    torch.manual_seed(0)
    reference = torch.randn(128)
    scales = [0.2, 0.7, 1.7, 5.0]
    for exponent in (-2, -1, 0, 1, 2):
        observations = [(s, reference * (s ** exponent)) for s in scales]
        fit = fit_length_exponent(reference, observations)
        assert fit.exponent == exponent
        assert fit.aggregate_gap < 1e-6
        assert expected_exponent_gap(reference, observations, exponent) < 1e-6


def test_flags_mixed_dimension_tensor():
    torch.manual_seed(1)
    a = torch.randn(256)
    b = torch.randn(256)
    reference = a + b
    # Deliberately mix an L^0 component and an L^1 component in one tensor.
    observations = [(s, a + s * b) for s in (0.25, 0.5, 2.0, 4.0)]
    fit = fit_length_exponent(reference, observations)
    assert fit.aggregate_gap > 0.2


def test_expected_contract_can_disagree_with_best_numerical_fit():
    x = torch.linspace(0.2, 2.0, 100)
    # A quantity intended to be L^-1 but numerically frozen under unit changes.
    observations = [(s, x.clone()) for s in (0.5, 2.0, 4.0)]
    fit = fit_length_exponent(x, observations)
    assert fit.exponent == 0
    assert fit.aggregate_gap < 1e-7
    assert expected_exponent_gap(x, observations, -1) > 0.5

import pytest
from src.dimensional_types import COVARIANCE, DIMENSIONLESS, INVERSE_LENGTH, LENGTH, LengthDim, add_type, arbitrary_neural_map_input


def test_length_algebra():
    assert LENGTH * LENGTH == COVARIANCE
    assert LENGTH / LENGTH == DIMENSIONLESS
    assert LENGTH ** -1 == INVERSE_LENGTH
    assert INVERSE_LENGTH ** -2 == COVARIANCE


def test_addition_requires_same_dimension():
    assert add_type(INVERSE_LENGTH, INVERSE_LENGTH) == INVERSE_LENGTH
    with pytest.raises(ValueError): add_type(LENGTH, INVERSE_LENGTH)


def test_generic_network_requires_dimensionless_inputs_by_default():
    arbitrary_neural_map_input(DIMENSIONLESS, DIMENSIONLESS)
    with pytest.raises(ValueError): arbitrary_neural_map_input(DIMENSIONLESS, LENGTH)

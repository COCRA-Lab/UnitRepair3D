from src.physical_type_graph import PhysicalTypeGraph


def test_inverse_depth_and_disparity_residual_are_inferred_from_metric_depth():
    g = PhysicalTypeGraph()
    g.anchor("metric_depth", 1)
    g.inverse("coarse_disparity", "metric_depth")
    g.add("refined_disparity", "coarse_disparity", "delta_disparity")
    result = g.solve()
    assert result.consistent
    assert result.require("metric_depth") == 1
    assert result.require("coarse_disparity") == -1
    assert result.require("delta_disparity") == -1
    assert result.require("refined_disparity") == -1


def test_gaussian_covariance_is_inferred_from_metric_scale():
    g = PhysicalTypeGraph()
    g.anchor("gaussian_scale", 1)
    g.power("gaussian_covariance", "gaussian_scale", 2)
    result = g.solve()
    assert result.consistent
    assert result.require("gaussian_covariance") == 2


def test_multiply_and_divide_propagate_both_directions_when_identifiable():
    g = PhysicalTypeGraph()
    g.anchor("length", 1)
    g.anchor("time", 0)  # time is dimensionless with respect to the length-unit action
    g.divide("velocity", "length", "time")
    g.multiply("recovered_length", "velocity", "time")
    result = g.solve()
    assert result.consistent
    assert result.require("velocity") == 1
    assert result.require("recovered_length") == 1


def test_contradiction_is_reported_instead_of_silently_overwriting_type():
    g = PhysicalTypeGraph()
    g.anchor("depth", 1)
    g.inverse("inverse_depth", "depth")
    g.anchor("inverse_depth", 0)
    result = g.solve()
    assert not result.consistent
    assert any("violated" in x or "conflict" in x for x in result.contradictions)


def test_unanchored_component_remains_unresolved_and_fail_closed():
    g = PhysicalTypeGraph()
    g.multiply("area", "width", "height")
    result = g.solve()
    assert result.consistent
    assert not result.fully_resolved
    assert result.exponents["area"] is None
    assert result.exponents["width"] is None
    assert result.exponents["height"] is None


def test_conflicting_anchors_are_reported():
    g = PhysicalTypeGraph()
    g.anchor("x", 1)
    g.anchor("x", -1)
    result = g.solve()
    assert not result.consistent
    assert any("conflicting anchors" in x for x in result.contradictions)

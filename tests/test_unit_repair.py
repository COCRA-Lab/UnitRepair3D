from dataclasses import dataclass

import pytest
import torch
from torch import nn

from src.unit_repair import (
    AttributeRule,
    ChannelRule,
    ModuleContract,
    OutputPathRule,
    ScalarAttributeContract,
    TensorPort,
    apply_empirical_correction,
    correction_power,
    install_repair,
    select_contracts_for_first_leak,
    select_contracts_for_groups,
    synthesize_plan,
)


class MixedCore(nn.Module):
    def __init__(self):
        super().__init__()
        conv = nn.Conv2d(2, 2, kernel_size=1, bias=True, dtype=torch.float64)
        with torch.no_grad():
            conv.weight.copy_(torch.tensor([[[[0.7]], [[-1.3]]], [[[0.2]], [[0.9]]]], dtype=torch.float64))
            conv.bias.copy_(torch.tensor([0.31, -0.27], dtype=torch.float64))
        # The contract is attached to the complete arbitrary learned map F,
        # including its non-homogeneous activation, not to an internal layer.
        self.block = nn.Sequential(conv, nn.Tanh())

    def forward(self, x):
        return self.block(x)


def mixed_contract():
    return ModuleContract(
        name="mixed learned interface",
        module_path="block",
        input_ports=(TensorPort(arg_index=0, rules=(
            ChannelRule(0, 0, 1, label="dimensionless feature"),
            ChannelRule(-1, 1, 2, label="disparity"),
        )),),
        output_rules=(
            ChannelRule(-1, 0, 1, label="delta disparity"),
            ChannelRule(0, 1, 2, label="density logit"),
        ),
        trace_nodes=("refine_feature", "delta_disparity"),
    )


class ExplicitUnitCarrier(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene_rescale = 0.15
        self.bias = nn.Parameter(torch.tensor(0.37, dtype=torch.float64), requires_grad=False)

    def forward(self, x):
        # The carrier is L^-1: x * r is dimensionless, while division by r
        # restores a world-length output. The nonlinear core need not itself be
        # homogeneous.
        return torch.tanh(x * self.scene_rescale + self.bias) / self.scene_rescale


def test_scalar_attribute_carrier_enforces_unit_law_and_restores_native_value():
    model = ExplicitUnitCarrier()
    x = torch.tensor([0.4, 1.2, 2.1], dtype=torch.float64)
    raw_native = model(x)
    contract = ScalarAttributeContract(
        name="explicit inverse-length checkpoint carrier",
        module_path="",
        attribute="scene_rescale",
        exponent=-1,
        repair_group="explicit_carrier",
    )
    state = {"a": 1.0}
    plan = synthesize_plan((), scalar_attribute_contracts=(contract,))
    installed = install_repair(model, plan, lambda: state["a"])
    try:
        torch.testing.assert_close(model(x), raw_native, rtol=0.0, atol=0.0)
        assert model.scene_rescale == 0.15
        for s in (0.25, 0.5, 2.0, 4.0):
            state["a"] = 1.0 / s
            ys = model(x * s)
            torch.testing.assert_close(ys, raw_native * s, rtol=1e-12, atol=1e-12)
            # Runtime mutation is scoped to the wrapped method call.
            assert model.scene_rescale == 0.15
        assert plan.conversion_count == 1
        cert = plan.identity_certificate()
        assert cert["exact_identity_by_construction"]
        assert cert["conversions"][0]["power_of_a"] == 1
    finally:
        installed.close()
    assert model.scene_rescale == 0.15


def test_scalar_attribute_carrier_rejects_integer_attribute():
    model = ExplicitUnitCarrier()
    model.scene_rescale = 1
    contract = ScalarAttributeContract(
        name="integer carrier",
        module_path="",
        attribute="scene_rescale",
        exponent=-1,
    )
    with pytest.raises(TypeError):
        install_repair(
            model,
            synthesize_plan((), scalar_attribute_contracts=(contract,)),
            lambda: 1.0,
        )


def test_scalar_attribute_carrier_rejects_non_scalar_tensor():
    model = ExplicitUnitCarrier()
    model.scene_rescale = torch.ones(2)
    contract = ScalarAttributeContract(
        name="bad carrier",
        module_path="",
        attribute="scene_rescale",
        exponent=-1,
    )
    with pytest.raises(TypeError):
        install_repair(
            model,
            synthesize_plan((), scalar_attribute_contracts=(contract,)),
            lambda: 1.0,
        )


def test_scalar_attribute_carrier_rejects_integer_scalar_tensor():
    model = ExplicitUnitCarrier()
    model.scene_rescale = torch.tensor(1, dtype=torch.int64)
    contract = ScalarAttributeContract(
        name="integer tensor carrier",
        module_path="",
        attribute="scene_rescale",
        exponent=-1,
    )
    with pytest.raises(TypeError, match="floating dtype"):
        install_repair(
            model,
            synthesize_plan((), scalar_attribute_contracts=(contract,)),
            lambda: 1.0,
        )


def test_scalar_attribute_carrier_restores_value_when_wrapped_method_raises():
    class RaisingCarrier(nn.Module):
        def __init__(self):
            super().__init__()
            self.scene_rescale = 0.15
            self.observed_inside = None

        def forward(self):
            self.observed_inside = self.scene_rescale
            raise RuntimeError("expected test failure")

    model = RaisingCarrier()
    contract = ScalarAttributeContract(
        name="exception-safe carrier",
        module_path="",
        attribute="scene_rescale",
        exponent=-1,
    )
    state = {"a": 0.5}
    installed = install_repair(
        model,
        synthesize_plan((), scalar_attribute_contracts=(contract,)),
        lambda: state["a"],
    )
    try:
        with pytest.raises(RuntimeError, match="expected test failure"):
            model()
        assert model.observed_inside == 0.075
        assert model.scene_rescale == 0.15
    finally:
        installed.close()
    assert model.scene_rescale == 0.15


def test_synthesized_mixed_channel_repair_is_exact_native_identity():
    torch.manual_seed(0)
    model = MixedCore()
    x = torch.randn(1, 2, 5, 7, dtype=torch.float64)
    raw = model(x)
    state = {"a": 1.0}
    plan = synthesize_plan((mixed_contract(),))
    installed = install_repair(model, plan, lambda: state["a"])
    try:
        repaired = model(x)
        torch.testing.assert_close(repaired, raw, rtol=0.0, atol=0.0)
        assert plan.identity_certificate()["exact_identity_by_construction"]
    finally:
        installed.close()


def test_synthesized_mixed_channel_repair_enforces_declared_laws_for_arbitrary_core():
    torch.manual_seed(1)
    model = MixedCore()
    x = torch.randn(1, 2, 4, 6, dtype=torch.float64)
    state = {"a": 1.0}
    plan = synthesize_plan((mixed_contract(),))
    installed = install_repair(model, plan, lambda: state["a"])
    try:
        y0 = model(x)
        for s in (0.3, 0.8, 1.25, 3.0):
            xs = x.clone()
            xs[:, 1:2] /= s  # disparity is L^-1
            state["a"] = 1.0 / s
            ys = model(xs)
            torch.testing.assert_close(ys[:, 0:1], y0[:, 0:1] / s, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(ys[:, 1:2], y0[:, 1:2], rtol=1e-12, atol=1e-12)
    finally:
        installed.close()


def test_empirical_correction_power_changes_observed_exponent_to_target():
    x = torch.linspace(0.2, 1.3, 17, dtype=torch.float64)
    observed_k, target_k = 0, -1
    assert correction_power(observed_k, target_k) == 1
    y0 = apply_empirical_correction(x, 1.0, observed_k, target_k)
    for s in (0.5, 2.0, 4.0):
        # Raw activation is frozen numerically (observed L^0); a=1/s.
        ys = apply_empirical_correction(x, 1.0 / s, observed_k, target_k)
        torch.testing.assert_close(ys, y0 / s, rtol=1e-12, atol=1e-12)


def test_first_leak_selects_whole_paired_interface_group():
    a = ModuleContract(
        name="pre", module_path="block.0", trace_nodes=("mixed_feature",), repair_group="refiner",
        input_ports=(TensorPort(arg_index=0, rules=(ChannelRule(-1),)),),
    )
    b = ModuleContract(
        name="post", module_path="block.1", trace_nodes=("delta",), repair_group="refiner",
        output_rules=(ChannelRule(-1),),
    )
    selected = select_contracts_for_first_leak("mixed_feature", (a, b))
    assert selected == (a, b)


def test_select_contracts_for_groups_preserves_contract_order_and_rejects_unknown():
    a = ModuleContract(name="a", module_path="block.0", repair_group="g1")
    b = ModuleContract(name="b", module_path="block.1", repair_group="g2")
    c = ModuleContract(name="c", module_path="block.2", repair_group="g1")
    assert select_contracts_for_groups(("g2", "g1"), (a, b, c)) == (a, b, c)
    with pytest.raises(KeyError):
        select_contracts_for_groups(("missing",), (a, b, c))


def test_synthesis_removes_dimensionless_noops():
    contract = ModuleContract(
        name="noop",
        module_path="block",
        input_ports=(TensorPort(arg_index=0, rules=(ChannelRule(0),)),),
        output_rules=(ChannelRule(0),),
    )
    plan = synthesize_plan((contract,))
    assert plan.module_contracts == ()
    assert plan.conversion_count == 0


class DirectForwardParent(nn.Module):
    """Mimics released code that bypasses Module.__call__ on a child."""
    def __init__(self):
        super().__init__()
        self.child = nn.Sequential(nn.Linear(1, 1, dtype=torch.float64), nn.Tanh())
        with torch.no_grad():
            self.child[0].weight.fill_(1.7)
            self.child[0].bias.fill_(0.23)

    def forward(self, x):
        return self.child.forward(x)


@dataclass
class MiniGaussian:
    means: torch.Tensor
    scales: torch.Tensor


class StructuredMethod(nn.Module):
    def postprocess(self, x):
        return ([MiniGaussian(means=x, scales=torch.ones_like(x))], None)

    def forward(self, x):
        return self.postprocess(x)


class StructuredRoot(nn.Module):
    def __init__(self):
        super().__init__()
        self.child = StructuredMethod()


def test_compiler_supports_named_method_and_nested_wildcard_output_path():
    model = StructuredRoot()
    contract = ModuleContract(
        name="nested metric scale",
        module_path="child",
        method_name="postprocess",
        output_paths=(OutputPathRule((0, "*", "scales"), +1, label="scales"),),
        repair_group="size",
    )
    state = {"a": 1.0}
    plan = synthesize_plan((contract,))
    installed = install_repair(model, plan, lambda: state["a"])
    try:
        x = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
        native = model.child.postprocess(x)[0][0].scales
        torch.testing.assert_close(native, torch.ones_like(x), rtol=0.0, atol=0.0)
        state["a"] = 0.5
        scaled = model.child.postprocess(x)[0][0].scales
        torch.testing.assert_close(scaled, 2.0 * torch.ones_like(x), rtol=0.0, atol=0.0)
        assert plan.conversion_count == 1
        assert plan.identity_certificate()["exact_identity_by_construction"]
    finally:
        installed.close()


def test_compiled_interface_covers_explicit_child_forward_calls():
    model = DirectForwardParent()
    contract = ModuleContract(
        name="direct-forward learned interface",
        module_path="child",
        input_ports=(TensorPort(arg_index=0, rules=(ChannelRule(-1),)),),
        output_rules=(ChannelRule(-1),),
    )
    state = {"a": 1.0}
    installed = install_repair(model, synthesize_plan((contract,)), lambda: state["a"])
    try:
        x = torch.tensor([[0.61]], dtype=torch.float64)
        y0 = model(x)
        state["a"] = 0.5
        ys = model(x / 2.0)
        torch.testing.assert_close(ys, y0 / 2.0, rtol=0.0, atol=0.0)
    finally:
        installed.close()

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.unit_abi import (
    PhysicalInterfaceLink,
    TypedPhysicalPort,
    UnitABI,
    UnitGaugeRegistry,
    install_multigauge_repair,
    link_tensor_units,
)
from src.unit_repair import ChannelRule, ModuleContract, RepairPlan, TensorPort


def test_link_tensor_units_obeys_length_exponent_law():
    meters = UnitABI("m", 1.0)
    centimeters = UnitABI("cm", 0.01)
    x_m = torch.tensor([2.0])
    assert torch.equal(
        link_tensor_units(
            x_m,
            exponent=1,
            source_unit_over_target_unit=meters.ratio_to(centimeters),
        ),
        torch.tensor([200.0]),
    )
    inv_m = torch.tensor([0.5])
    assert torch.equal(
        link_tensor_units(
            inv_m,
            exponent=-1,
            source_unit_over_target_unit=meters.ratio_to(centimeters),
        ),
        torch.tensor([0.005]),
    )
    dimensionless = torch.tensor([3.0])
    assert link_tensor_units(
        dimensionless,
        exponent=0,
        source_unit_over_target_unit=100.0,
    ) is dimensionless


def test_unit_abi_rejects_nonpositive_units_and_ratios():
    with pytest.raises(ValueError):
        UnitABI("bad", 0.0)
    with pytest.raises(ValueError):
        link_tensor_units(
            torch.ones(1), exponent=1, source_unit_over_target_unit=0.0
        )


def test_physical_interface_link_converts_mixed_length_powers():
    meters = UnitABI("meter checkpoint", 1.0)
    centimeters = UnitABI("centimeter API", 0.01)
    link = PhysicalInterfaceLink(
        "metric API",
        meters,
        centimeters,
        (
            TypedPhysicalPort("depth", 1),
            TypedPhysicalPort("disparity", -1),
            TypedPhysicalPort("covariance", 2),
            TypedPhysicalPort("rgb", 0),
        ),
    )
    assert link.factor("depth") == pytest.approx(100.0)
    assert link.factor("disparity") == pytest.approx(0.01)
    assert link.factor("covariance") == pytest.approx(10000.0)
    assert torch.equal(link.convert("depth", torch.tensor([2.0])), torch.tensor([200.0]))
    assert torch.equal(link.convert("disparity", torch.tensor([0.5])), torch.tensor([0.005]))
    rgb = torch.tensor([0.2, 0.7])
    assert link.convert("rgb", rgb) is rgb


def test_physical_interface_links_compose_and_invert_exactly():
    ports = (TypedPhysicalPort("depth", 1), TypedPhysicalPort("inverse_depth", -1))
    meters = UnitABI("m", 1.0)
    centimeters = UnitABI("cm", 0.01)
    millimeters = UnitABI("mm", 0.001)
    m_to_cm = PhysicalInterfaceLink("m->cm", meters, centimeters, ports)
    cm_to_mm = PhysicalInterfaceLink("cm->mm", centimeters, millimeters, ports)
    m_to_mm = m_to_cm.compose(cm_to_mm)
    x = torch.tensor([1.25])
    assert torch.equal(m_to_mm.convert("depth", x), torch.tensor([1250.0]))
    assert torch.allclose(
        m_to_mm.inverse().convert("depth", m_to_mm.convert("depth", x)), x
    )
    cert = m_to_mm.certificate()
    assert cert["source_unit_over_target_unit"] == pytest.approx(1000.0)
    factors = {row["port"]: row["factor"] for row in cert["ports"]}
    assert factors == pytest.approx({"depth": 1000.0, "inverse_depth": 0.001})


def test_physical_interface_link_fails_closed_on_unknown_or_incompatible_ports():
    meters = UnitABI("m", 1.0)
    centimeters = UnitABI("cm", 0.01)
    millimeters = UnitABI("mm", 0.001)
    depth = PhysicalInterfaceLink(
        "depth", meters, centimeters, (TypedPhysicalPort("depth", 1),)
    )
    with pytest.raises(KeyError):
        depth.convert("covariance", torch.ones(1))
    with pytest.raises(ValueError):
        depth.compose(
            PhysicalInterfaceLink(
                "wrong-mid", millimeters, meters, (TypedPhysicalPort("depth", 1),)
            )
        )
    with pytest.raises(ValueError):
        depth.compose(
            PhysicalInterfaceLink(
                "wrong-port", centimeters, meters, (TypedPhysicalPort("depth", 2),)
            )
        )


class _Affine(nn.Module):
    def __init__(self, bias: float):
        super().__init__()
        self.bias = float(bias)

    def forward(self, x):
        return x + self.bias


class _TwoFrozenInterfaces(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = _Affine(3.0)
        self.b = _Affine(-7.0)


def _contract(name: str, path: str, group: str) -> ModuleContract:
    rule = ChannelRule(exponent=1, label="length")
    return ModuleContract(
        name=name,
        module_path=path,
        input_ports=(TensorPort(rules=(rule,), arg_index=0),),
        output_rules=(rule,),
        repair_group=group,
    )


def test_multigauge_repair_routes_different_local_ratios():
    model = _TwoFrozenInterfaces()
    ca = _contract("interface-a", "a", "group-a")
    cb = _contract("interface-b", "b", "group-b")
    plan = RepairPlan(module_contracts=(ca, cb), source="test")

    gauges = UnitGaugeRegistry({"group-a": 2.0, "group-b": 0.5})
    installed = install_multigauge_repair(model, plan, gauges)
    try:
        # For k=1 and arbitrary F, C_a[F](x)=F(a*x)/a.
        xa = torch.tensor([5.0])
        xb = torch.tensor([5.0])
        assert torch.equal(model.a(xa), torch.tensor([6.5]))  # (10+3)/2
        assert torch.equal(model.b(xb), torch.tensor([-9.0]))  # (2.5-7)/0.5
    finally:
        installed.close()

    # Closing restores the exact frozen functions.
    assert torch.equal(model.a(torch.tensor([5.0])), torch.tensor([8.0]))
    assert torch.equal(model.b(torch.tensor([5.0])), torch.tensor([-2.0]))


def test_multigauge_registry_fails_closed_when_binding_missing():
    model = _TwoFrozenInterfaces()
    ca = _contract("interface-a", "a", "group-a")
    cb = _contract("interface-b", "b", "group-b")
    plan = RepairPlan(module_contracts=(ca, cb), source="test")
    with pytest.raises(KeyError):
        install_multigauge_repair(
            model,
            plan,
            UnitGaugeRegistry({"group-a": 1.0}),
        )
    # Partial install must have been rolled back after the failure.
    assert torch.equal(model.a(torch.tensor([1.0])), torch.tensor([4.0]))


def test_registry_contract_name_overrides_group_and_default():
    c = _contract("interface-a", "a", "shared")
    plan = RepairPlan(module_contracts=(c,))
    reg = UnitGaugeRegistry({"shared": 2.0, "interface-a": 3.0}, default=4.0)
    assert reg.snapshot(plan) == {"interface-a": 3.0}

import torch
from torch import nn

from src.contract_trace import (
    ContractPortTracer,
    failing_repair_groups,
    first_failing_typed_port,
    fit_contract_ports,
)
from src.unit_repair import ChannelRule, ModuleContract, OutputPathRule, TensorPort


class ToyTypedPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.good = nn.Identity()
        self.bad = nn.Linear(1, 1, bias=True, dtype=torch.float64)
        with torch.no_grad():
            self.bad.weight.fill_(1.4)
            self.bad.bias.fill_(0.37)

    def forward(self, x):
        x = self.good.forward(x)  # exercise explicit child.forward path
        return self.bad(x)


def contracts():
    return (
        ModuleContract(
            name="good inverse-length interface",
            module_path="good",
            input_ports=(TensorPort(arg_index=0, rules=(ChannelRule(-1, label="good in"),)),),
            output_rules=(ChannelRule(-1, label="good out"),),
            repair_group="good_group",
        ),
        ModuleContract(
            name="biased inverse-length interface",
            module_path="bad",
            input_ports=(TensorPort(arg_index=0, rules=(ChannelRule(-1, label="bad in"),)),),
            output_rules=(ChannelRule(-1, label="bad out"),),
            repair_group="bad_group",
        ),
    )


def capture(model, tracer, x):
    tracer.clear()
    with torch.no_grad():
        model(x)
    return tracer.snapshot(), tracer.execution_order(), dict(tracer.endpoints)


def test_contract_tracer_finds_first_bad_typed_output_without_hidden_annotations():
    model = ToyTypedPipeline()
    tracer = ContractPortTracer(model, contracts()).install()
    try:
        x = torch.tensor([[0.2], [0.8], [1.3]], dtype=torch.float64)
        ref, order, endpoints = capture(model, tracer, x)
        obs = []
        for s in (0.5, 2.0, 4.0):
            got, got_order, got_endpoints = capture(model, tracer, x / s)
            assert got_order == order
            assert got_endpoints == endpoints
            obs.append((s, got))
        rows = fit_contract_ports(endpoints, order, ref, obs)
        first = first_failing_typed_port(rows, semantic_gap_threshold=1e-8)
        assert first is not None
        assert first.endpoint.contract_name == "biased inverse-length interface"
        assert first.endpoint.side == "output"
        assert first.endpoint.repair_group == "bad_group"
        # Input to the arbitrary biased map is still physically correct.
        bad_input = next(r for r in rows if r.endpoint.label == "bad in")
        assert not bad_input.failed(1e-8)
        assert failing_repair_groups(rows, semantic_gap_threshold=1e-8) == ("bad_group",)
    finally:
        tracer.close()


def test_contract_tracer_supports_named_method_nested_output_paths():
    from dataclasses import dataclass

    @dataclass
    class G:
        means: torch.Tensor
        scales: torch.Tensor

    class Child(nn.Module):
        def postprocess(self, x):
            return ([G(means=x, scales=torch.ones_like(x))], None)

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = Child()

    model = Root()
    cs = (
        ModuleContract(
            name="metric means diagnostic",
            module_path="child",
            method_name="postprocess",
            output_paths=(OutputPathRule((0, "*", "means"), +1, label="means"),),
        ),
        ModuleContract(
            name="metric scales repair",
            module_path="child",
            method_name="postprocess",
            output_paths=(OutputPathRule((0, "*", "scales"), +1, label="scales"),),
            repair_group="size",
        ),
    )
    tracer = ContractPortTracer(model, cs).install()
    try:
        x = torch.tensor([[0.2], [0.8], [1.3]], dtype=torch.float64)
        tracer.clear(); model.child.postprocess(x)
        ref, order, endpoints = tracer.snapshot(), tracer.execution_order(), dict(tracer.endpoints)
        obs = []
        for s in (0.5, 2.0, 4.0):
            tracer.clear(); model.child.postprocess(x * s)
            obs.append((s, tracer.snapshot()))
        rows = fit_contract_ports(endpoints, order, ref, obs)
        means = next(r for r in rows if r.endpoint.label == "means")
        scales = next(r for r in rows if r.endpoint.label == "scales")
        assert not means.failed(1e-8)
        assert scales.failed(1e-8)
        assert failing_repair_groups(rows, semantic_gap_threshold=1e-8) == ("size",)
    finally:
        tracer.close()


def test_contract_tracer_supports_mixed_channel_slices():
    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Identity()
        def forward(self, x):
            return self.block(x)

    model = Mixed()
    contract = ModuleContract(
        name="mixed",
        module_path="block",
        input_ports=(TensorPort(arg_index=0, rules=(
            ChannelRule(0, 0, 1, label="feature"),
            ChannelRule(-1, 1, 2, label="disparity"),
        )),),
    )
    tracer = ContractPortTracer(model, (contract,)).install()
    try:
        x = torch.tensor([[[1.0], [2.0]]])
        ref, order, endpoints = capture(model, tracer, x)
        obs = []
        for s in (0.5, 2.0):
            xs = x.clone(); xs[:, 1:2] /= s
            got, _, _ = capture(model, tracer, xs)
            obs.append((s, got))
        rows = fit_contract_ports(endpoints, order, ref, obs)
        assert all(not row.failed(1e-7) for row in rows)
    finally:
        tracer.close()

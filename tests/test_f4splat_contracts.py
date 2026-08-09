from dataclasses import dataclass

import torch
from torch import nn

from src.reconstruction_contracts import (
    first_leak_f4splat_plan,
    full_f4splat_plan,
)
from src.unit_repair import install_repair


@dataclass
class G:
    means: torch.Tensor
    scales: torch.Tensor


class Encoder(nn.Module):
    def postprocess_3dgs(self, means):
        # Mimic the released F4Splat asymmetry: means inherit the current world
        # gauge while Gaussian size is generated as an absolute numerical value.
        return ([G(means=means, scales=torch.ones_like(means))], None)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()


def test_f4splat_full_plan_repairs_only_size_not_already_correct_means():
    model = Model()
    state = {"a": 1.0}
    plan = full_f4splat_plan(model)
    assert plan.conversion_count == 1
    assert [c.repair_group for c in plan.module_contracts] == ["f4splat_gaussian_size"]
    installed = install_repair(model, plan, lambda: state["a"])
    try:
        x = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
        native = model.encoder.postprocess_3dgs(x)[0][0]
        torch.testing.assert_close(native.means, x, rtol=0.0, atol=0.0)
        torch.testing.assert_close(native.scales, torch.ones_like(x), rtol=0.0, atol=0.0)

        # Passive world scaling s=2 => a=1/s. Means arrive already scaled from
        # the backbone; the compiler must not scale them a second time.
        state["a"] = 0.5
        scaled = model.encoder.postprocess_3dgs(2.0 * x)[0][0]
        torch.testing.assert_close(scaled.means, 2.0 * x, rtol=0.0, atol=0.0)
        torch.testing.assert_close(scaled.scales, 2.0 * torch.ones_like(x), rtol=0.0, atol=0.0)
    finally:
        installed.close()


def test_f4splat_first_leak_selects_size_group():
    model = Model()
    plan = first_leak_f4splat_plan(model, "f4splat_gaussian_scales")
    assert plan.conversion_count == 1
    assert len(plan.module_contracts) == 1
    assert plan.module_contracts[0].repair_group == "f4splat_gaussian_size"
    assert plan.identity_certificate()["exact_identity_by_construction"]

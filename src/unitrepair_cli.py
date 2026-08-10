"""Minimal CLI for declarative UnitRepair physical contracts.

Examples:

  python -m src.unitrepair_cli derive-types specs/depthsplat.json
  python -m src.unitrepair_cli compile-spec specs/mvsplat.json \
      --param cfg.depth_unet_feat_dim=32 --param cfg.gaussians_per_pixel=1

The CLI does not load research checkpoints.  It validates/compiles the portable
physical contract layer and emits a machine-readable RepairPlan.  Real model
runners install that plan around a frozen checkpoint and measure the independent
boundary laws.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

from .contract_spec import compile_contract_spec, derive_contract_spec_types
from .unit_repair import synthesize_plan


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _parameter_model(items: list[str]):
    """Build a lightweight nested attribute object for dynamic spec integers."""
    root: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--param expects dotted.path=value, got {item!r}")
        path, raw_value = item.split("=", 1)
        pieces = [x for x in path.split(".") if x]
        if not pieces:
            raise ValueError(f"empty --param path in {item!r}")
        node = root
        for piece in pieces[:-1]:
            child = node.setdefault(piece, {})
            if not isinstance(child, dict):
                raise ValueError(f"parameter path collision at {piece!r}")
            node = child
        node[pieces[-1]] = _coerce(raw_value)

    def convert(x):
        if isinstance(x, dict):
            return SimpleNamespace(**{k: convert(v) for k, v in x.items()})
        return x

    return convert(root) if root else None


def _plan_dict(compiled) -> dict:
    plan = synthesize_plan(
        compiled.module_contracts,
        compiled.literal_contracts,
        scalar_attribute_contracts=compiled.scalar_attribute_contracts,
        source=f"declarative spec: {compiled.source}",
    )
    return {
        "spec_name": compiled.name,
        "spec_source": compiled.source,
        "derived_exponents": dict(compiled.derived_exponents),
        "plan": {
            "source": plan.source,
            "conversion_count": plan.conversion_count,
            "module_contracts": [asdict(x) for x in plan.module_contracts],
            "literal_contracts": [asdict(x) for x in plan.literal_contracts],
            "scalar_attribute_contracts": [asdict(x) for x in plan.scalar_attribute_contracts],
            "identity_certificate": plan.identity_certificate(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="unitrepair", description="Inspect and compile declarative UnitRepair physical contracts")
    sub = parser.add_subparsers(dest="command", required=True)

    derive = sub.add_parser("derive-types", help="solve the symbolic L^k graph in a spec")
    derive.add_argument("spec")

    compile_p = sub.add_parser("compile-spec", help="compile a spec into a RepairPlan and native-identity certificate")
    compile_p.add_argument("spec")
    compile_p.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="DOTTED.PATH=VALUE",
        help="model attribute used by dynamic channel expressions; repeat as needed",
    )

    args = parser.parse_args(argv)
    if args.command == "derive-types":
        out = {
            "spec": args.spec,
            "derived_exponents": derive_contract_spec_types(args.spec),
        }
    else:
        model = _parameter_model(args.param)
        out = _plan_dict(compile_contract_spec(args.spec, model=model))
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

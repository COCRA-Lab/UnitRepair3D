"""Executable physical-type views for the supported reconstruction families.

The declarative files under ``specs/`` are the single source of truth for both
physical relations and semantic interface locations.  This module exposes only
the resolved ``L^k`` dictionaries used by tests, reporting, and model-facing
helpers.
"""
from __future__ import annotations

from pathlib import Path

from .contract_spec import derive_contract_spec_types

ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = ROOT / "specs"


def depthsplat_physical_types() -> dict[str, int]:
    return derive_contract_spec_types(SPEC_DIR / "depthsplat.json")


def mvsplat_physical_types() -> dict[str, int]:
    return derive_contract_spec_types(SPEC_DIR / "mvsplat.json")


def f4splat_physical_types() -> dict[str, int]:
    return derive_contract_spec_types(SPEC_DIR / "f4splat.json")


def all_reconstruction_physical_types() -> dict[str, dict[str, int]]:
    return {
        "DepthSplat": depthsplat_physical_types(),
        "MVSplat": mvsplat_physical_types(),
        "F4Splat": f4splat_physical_types(),
    }

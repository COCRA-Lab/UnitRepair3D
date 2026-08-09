"""A tiny algebra for auditing physical length dimensions in neural geometry code.

This is deliberately not a symbolic-units package. It tracks only the exponent
of one base dimension, world length L, which is the gauge stressed in our 3D
reconstruction experiments.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class LengthDim:
    exponent: int = 0

    def __mul__(self, other: "LengthDim") -> "LengthDim":
        return LengthDim(self.exponent + other.exponent)

    def __truediv__(self, other: "LengthDim") -> "LengthDim":
        return LengthDim(self.exponent - other.exponent)

    def __pow__(self, power: int) -> "LengthDim":
        return LengthDim(self.exponent * power)

    @property
    def dimensionless(self) -> bool:
        return self.exponent == 0

    def label(self) -> str:
        if self.exponent == 0:
            return "1"
        return "L" if self.exponent == 1 else f"L^{self.exponent}"


DIMENSIONLESS = LengthDim(0)
LENGTH = LengthDim(1)
INVERSE_LENGTH = LengthDim(-1)
COVARIANCE = LengthDim(2)


def add_type(a: LengthDim, b: LengthDim) -> LengthDim:
    """Addition/subtraction is physically meaningful only for equal dimensions."""
    if a != b:
        raise ValueError(f"cannot add {a.label()} and {b.label()}")
    return a


def arbitrary_neural_map_input(*dims: LengthDim) -> None:
    """Conservative audit rule for ordinary learned blocks.

    A generic biased/non-homogeneous MLP/CNN/Transformer is guaranteed to be
    units-agnostic only when its numeric inputs are dimensionless. More special
    equivariant maps are possible, but must be justified separately rather than
    silently mixing fixed learned weights with dimensional coordinates.
    """
    bad = [d.label() for d in dims if not d.dimensionless]
    if bad:
        raise ValueError(f"generic learned map receives dimensional inputs: {bad}; normalize them or use a typed equivariant map")

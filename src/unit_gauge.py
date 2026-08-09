"""Physical-unit gauge utilities for feed-forward 3D reconstruction.

A positive change of world length unit acts by

    z' = s**k * z,

where ``k`` is the length exponent of a quantity: metric depth and camera
translation have k=+1, inverse depth/disparity k=-1, covariance k=+2, and
ordinary image/features/probabilities k=0.

If a reference unit ``u`` has exponent +1 and transforms as u' = s u, then
``z / u**k`` is dimensionless. Equivalently, if ``a`` is an inverse-length
unit ratio (a' = a/s), a quantity with exponent k can be mapped to reference
checkpoint units by multiplying by ``a**k``.

These helpers intentionally implement only unit bookkeeping. They do not
estimate metric scale and make no claim that a chosen coordinate gauge is
physically privileged.
"""
from __future__ import annotations

import torch
from torch import Tensor


def inverse_depth_span(near: Tensor, far: Tensor, eps: float = 1e-12) -> Tensor:
    """Return 1/near - 1/far, a positive quantity with length exponent -1."""
    if torch.any(near <= 0) or torch.any(far <= 0):
        raise ValueError("near/far must be positive")
    span = near.reciprocal() - far.reciprocal()
    if torch.any(span <= eps):
        raise ValueError("near must be strictly smaller than far")
    return span


def inverse_length_unit_ratio(
    near: Tensor,
    far: Tensor,
    reference_near: float,
    reference_far: float,
) -> Tensor:
    """Current/reference inverse-length unit ratio.

    Under an equivalent world rescaling by ``s``, with near/far both multiplied
    by ``s``, the returned ratio transforms exactly as ``a -> a/s``.
    """
    current = inverse_depth_span(near, far)
    ref_near = torch.as_tensor(reference_near, dtype=near.dtype, device=near.device)
    ref_far = torch.as_tensor(reference_far, dtype=far.dtype, device=far.device)
    reference = inverse_depth_span(ref_near, ref_far)
    return current / reference


def camera_rms_length_unit(c2w: Tensor, eps: float = 1e-12) -> Tensor:
    """Translation-invariant, positively homogeneous camera-set length unit.

    Returns the RMS distance of camera centers from their centroid. It has
    length exponent +1 and therefore scales by ``s`` under a global Sim(3)
    scale while being invariant to global translation and rotation.
    """
    if c2w.shape[-2:] != (4, 4):
        raise ValueError("c2w must end in [4, 4]")
    centers = c2w[..., :3, 3]
    # View dimension is the third-to-last dimension: [..., V, 4, 4].
    centered = centers - centers.mean(dim=-2, keepdim=True)
    rms = torch.sqrt(centered.square().sum(dim=-1).mean(dim=-1))
    return rms.clamp_min(eps)


def to_reference_units(x: Tensor, inverse_length_ratio: Tensor | float, length_exponent: int) -> Tensor:
    """Express a dimensional tensor in checkpoint/reference units.

    If ``a`` is current/reference inverse-length ratio, then a quantity with
    length exponent ``k`` maps to reference units as ``x_ref = x * a**k``.
    Examples: metric depth (k=+1) multiplies by a; inverse depth (k=-1)
    divides by a; covariance (k=+2) multiplies by a^2.
    """
    a = torch.as_tensor(inverse_length_ratio, dtype=x.dtype, device=x.device)
    return x * a.pow(length_exponent)


def from_reference_units(x: Tensor, inverse_length_ratio: Tensor | float, length_exponent: int) -> Tensor:
    """Map a checkpoint/reference-unit quantity back to the current unit gauge."""
    a = torch.as_tensor(inverse_length_ratio, dtype=x.dtype, device=x.device)
    return x * a.pow(-length_exponent)


def dimensionless_ratio(x: Tensor, length_unit: Tensor | float, length_exponent: int) -> Tensor:
    """Form the Buckingham-Pi-style dimensionless ratio x / u**k."""
    u = torch.as_tensor(length_unit, dtype=x.dtype, device=x.device)
    return x / u.pow(length_exponent)


def retrofit_unary_map(
    fn,
    x: Tensor,
    inverse_length_ratio: Tensor | float,
    input_exponent: int,
    output_exponent: int,
) -> Tensor:
    """Wrap an arbitrary checkpoint map in an exact dimensional contract.

    Let ``a`` be the current/reference inverse-length ratio.  A checkpoint map
    ``fn`` was learned in its native numerical unit convention and need not be
    homogeneous or otherwise scale equivariant.  We first express its input in
    checkpoint units, evaluate the *unchanged* map, and then restore the output
    to the current unit gauge::

        F_a(x) = from_ref(fn(to_ref(x, a, k_in)), a, k_out)

    If a legal world-unit rescaling by ``s`` gives ``x_s=s**k_in*x`` and
    ``a_s=a/s``, then ``F_{a_s}(x_s)=s**k_out*F_a(x)`` for any deterministic
    ``fn``.  At the released checkpoint convention ``a=1``, both conversions
    are exact algebraic identities, so ``F_1(x)=fn(x)``.  This is the core
    native-identity retrofit used for learned depth/disparity residual blocks.
    """
    x_ref = to_reference_units(x, inverse_length_ratio, input_exponent)
    y_ref = fn(x_ref)
    return from_reference_units(y_ref, inverse_length_ratio, output_exponent)

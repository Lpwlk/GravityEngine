"""Energy, momentum and angular momentum diagnostics.

All per-body quantities are returned as arrays; system totals are sums of the
per-body values (potential energy is split ½mᵢφᵢ so the per-body terms add up
to the pair sum without double counting).
"""

from __future__ import annotations

import numpy as np

from ..core.state import BoolArray, FloatArray


def kinetic_energy(mass: FloatArray, vel: FloatArray, frame_vel: FloatArray | None = None):
    """Per-body kinetic energy ½ m |v - v_frame|², shape ``(N,)``."""
    v = vel if frame_vel is None else vel - frame_vel
    return 0.5 * mass * np.einsum("ij,ij->i", v, v)


def potential_energy(mass: FloatArray, phi: FloatArray) -> FloatArray:
    """Per-body share of the potential energy, ½ mᵢ φᵢ, shape ``(N,)``."""
    return 0.5 * mass * phi


def linear_momentum(mass: FloatArray, vel: FloatArray) -> FloatArray:
    """Per-body momentum m v, shape ``(N, 3)``."""
    return mass[:, None] * vel


def angular_momentum(
    mass: FloatArray,
    pos: FloatArray,
    vel: FloatArray,
    origin: FloatArray | None = None,
    origin_vel: FloatArray | None = None,
) -> FloatArray:
    """Per-body angular momentum m (r - r₀) × (v - v₀), shape ``(N, 3)``."""
    r = pos if origin is None else pos - origin
    v = vel if origin_vel is None else vel - origin_vel
    return mass[:, None] * np.cross(r, v)


def virial_ratio(kinetic_com: float, potential: float) -> float:
    """2K / |U|; 1 for a system in virial equilibrium."""
    return 2.0 * kinetic_com / abs(potential) if potential != 0 else np.nan


def bound_mask(
    vel: FloatArray, phi: FloatArray, com_vel: FloatArray, alive: BoolArray | None = None
) -> BoolArray:
    """Bodies whose specific energy relative to the centre of mass is negative."""
    v = vel - com_vel
    e = 0.5 * np.einsum("ij,ij->i", v, v) + phi
    mask = e < 0
    return mask if alive is None else mask & alive

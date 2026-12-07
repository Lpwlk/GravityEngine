"""Vectorized direct-summation Newtonian gravity (O(N²), Plummer softening)."""

from __future__ import annotations

import numpy as np

from .state import BoolArray, FloatArray


def _masked(mass: FloatArray, active: BoolArray | None) -> FloatArray:
    return mass if active is None else np.where(active, mass, 0.0)


def _inv_r2(pos: FloatArray, softening: float) -> tuple[FloatArray, FloatArray]:
    # d[i, j] = r_j - r_i  (vector from i to j)
    d = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]
    r2 = np.einsum("ijk,ijk->ij", d, d)
    if softening:
        r2 += softening * softening
    np.fill_diagonal(r2, np.inf)
    with np.errstate(divide="ignore"):
        inv_r2 = 1.0 / r2
    return d, inv_r2


def accelerations(
    pos: FloatArray,
    mass: FloatArray,
    G: float,
    softening: float = 0.0,
    active: BoolArray | None = None,
) -> FloatArray:
    """Gravitational acceleration on every body, shape ``(N, 3)``.

    Inactive bodies (``active=False``) exert no force but still feel the field.
    """
    m = _masked(mass, active)
    d, inv_r2 = _inv_r2(pos, softening)
    inv_r3 = inv_r2 * np.sqrt(inv_r2)
    return G * np.einsum("ij,ijk->ik", inv_r3 * m[np.newaxis, :], d)


def accelerations_and_potential(
    pos: FloatArray,
    mass: FloatArray,
    G: float,
    softening: float = 0.0,
    active: BoolArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Acceleration ``(N, 3)`` and specific potential φ ``(N,)`` in one pass.

    φᵢ = -G Σⱼ mⱼ / √(rᵢⱼ² + ε²). The system potential energy is ½ Σᵢ mᵢ φᵢ.
    """
    m = _masked(mass, active)
    d, inv_r2 = _inv_r2(pos, softening)
    inv_r = np.sqrt(inv_r2)
    acc = G * np.einsum("ij,ijk->ik", (inv_r2 * inv_r) * m[np.newaxis, :], d)
    phi = -G * (inv_r @ m)
    return acc, phi


def pairwise_distances(pos: FloatArray) -> FloatArray:
    """Matrix of separations ``|r_i - r_j|`` with ``inf`` on the diagonal."""
    d = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]
    r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
    np.fill_diagonal(r, np.inf)
    return r

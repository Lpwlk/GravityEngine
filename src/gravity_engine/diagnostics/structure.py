"""Spatial structure diagnostics: separations and mass-enclosing radii."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.forces import pairwise_distances
from ..core.state import BoolArray, FloatArray


def min_separation(pos: FloatArray, alive: BoolArray | None = None) -> tuple[float, int, int]:
    """Smallest pairwise distance among alive bodies and the pair ``(i, j)``.

    Returns ``(nan, -1, -1)`` when fewer than two bodies are alive.
    """
    idx = np.arange(len(pos)) if alive is None else np.flatnonzero(alive)
    if len(idx) < 2:
        return float("nan"), -1, -1
    r = pairwise_distances(pos[idx])
    flat = int(np.argmin(r))
    i, j = divmod(flat, len(idx))
    return float(r[i, j]), int(idx[i]), int(idx[j])


def lagrangian_radii(
    pos: FloatArray,
    mass: FloatArray,
    center: FloatArray,
    fractions: Sequence[float] = (0.1, 0.5, 0.9),
) -> FloatArray:
    """Radii around ``center`` enclosing the given fractions of total mass."""
    total = mass.sum()
    if total <= 0:
        return np.full(len(fractions), np.nan)
    r = np.linalg.norm(pos - center, axis=1)
    order = np.argsort(r)
    cum = np.cumsum(mass[order]) / total
    out = np.empty(len(fractions))
    for k, f in enumerate(fractions):
        out[k] = r[order][min(np.searchsorted(cum, f), len(r) - 1)]
    return out

"""Keplerian orbital elements.

Angles are in radians. Conventions: inclination ``inc`` from the reference
(x-y) plane, longitude of ascending node ``raan`` measured from +x, argument of
periapsis ``argp`` from the node, true anomaly ``nu`` from periapsis.

Degenerate cases are handled with standard substitutes: for equatorial orbits
the node line is taken as +x (so ``argp`` becomes the longitude of periapsis),
and for circular orbits ``argp = 0`` and ``nu`` is the argument of latitude.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..core.state import FloatArray

ELEMENT_NAMES = ("a", "e", "inc", "raan", "argp", "nu", "period", "specific_energy")

_TWO_PI = 2.0 * np.pi


def _dot(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.sum(a * b, axis=-1)


def state_to_elements(r: ArrayLike, v: ArrayLike, mu: ArrayLike) -> dict[str, FloatArray]:
    """Osculating elements of relative state ``(r, v)`` with gravitational parameter ``mu``.

    ``r`` and ``v`` have shape ``(..., 3)``; ``mu`` broadcasts against ``(...)``.
    Unbound orbits get ``a < 0`` (hyperbolic) and ``period = nan``.
    """
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    mu = np.broadcast_to(np.asarray(mu, dtype=np.float64), r.shape[:-1])

    with np.errstate(divide="ignore", invalid="ignore"):
        rmag = np.linalg.norm(r, axis=-1)
        v2 = _dot(v, v)
        h = np.cross(r, v)
        hmag = np.linalg.norm(h, axis=-1)
        h_hat = h / hmag[..., None]

        n = np.stack([-h[..., 1], h[..., 0], np.zeros_like(hmag)], axis=-1)
        nmag = np.linalg.norm(n, axis=-1)
        equatorial = nmag <= 1e-12 * hmag
        x_axis = np.broadcast_to(np.array([1.0, 0.0, 0.0]), n.shape)
        n_hat = np.where(equatorial[..., None], x_axis, n / nmag[..., None])

        e_vec = ((v2 - mu / rmag)[..., None] * r - _dot(r, v)[..., None] * v) / mu[..., None]
        e = np.linalg.norm(e_vec, axis=-1)
        circular = e <= 1e-10
        p_hat = np.where(circular[..., None], n_hat, e_vec / e[..., None])

        energy = 0.5 * v2 - mu / rmag
        a = -mu / (2.0 * energy)
        inc = np.arccos(np.clip(h[..., 2] / hmag, -1.0, 1.0))
        raan = np.where(equatorial, 0.0, np.arctan2(n[..., 1], n[..., 0]) % _TWO_PI)
        argp = np.where(
            circular,
            0.0,
            np.arctan2(_dot(np.cross(n_hat, e_vec), h_hat), _dot(n_hat, e_vec)) % _TWO_PI,
        )
        nu = np.arctan2(_dot(np.cross(p_hat, r), h_hat), _dot(p_hat, r)) % _TWO_PI
        period = np.where(energy < 0, _TWO_PI * np.sqrt(np.abs(a) ** 3 / mu), np.nan)

    return {
        "a": a,
        "e": e,
        "inc": inc,
        "raan": raan,
        "argp": argp,
        "nu": nu,
        "period": period,
        "specific_energy": energy,
    }


def solve_kepler(M: ArrayLike, e: ArrayLike, tol: float = 1e-13, max_iter: int = 50):
    """Eccentric anomaly E from mean anomaly M for elliptic orbits (Newton iteration)."""
    M = np.asarray(M, dtype=np.float64) % _TWO_PI
    e = np.asarray(e, dtype=np.float64)
    if np.any((e < 0) | (e >= 1)):
        raise ValueError("solve_kepler requires 0 <= e < 1")
    E = np.where(e < 0.8, M, np.pi)
    for _ in range(max_iter):
        delta = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - delta
        if np.all(np.abs(delta) < tol):
            break
    return E


def _rotation(inc: float, raan: float, argp: float) -> FloatArray:
    """Perifocal → reference frame rotation Rz(raan) · Rx(inc) · Rz(argp)."""
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(argp), np.sin(argp)
    return np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ]
    )


def elements_to_state(
    a: float,
    e: float,
    mu: float,
    inc: float = 0.0,
    raan: float = 0.0,
    argp: float = 0.0,
    *,
    M: float | None = None,
    nu: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Relative position and velocity from classical elements.

    Give either the mean anomaly ``M`` (elliptic orbits) or the true anomaly ``nu``.
    """
    if (M is None) == (nu is None):
        raise ValueError("Give exactly one of M (mean anomaly) or nu (true anomaly)")
    if a <= 0 or not 0 <= e < 1:
        raise ValueError("elements_to_state supports bound orbits only (a > 0, 0 <= e < 1)")
    if M is not None:
        E = float(solve_kepler(M, e))
        nu = 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(nu))
    r_pf = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    v_pf = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    R = _rotation(inc, raan, argp)
    return R @ r_pf, R @ v_pf


def osculating_elements(
    pos: FloatArray, vel: FloatArray, mass: FloatArray, G: float, primary: int
) -> dict[str, FloatArray]:
    """Elements of every body relative to body ``primary`` (two-body approximation).

    The primary's own entries are ``nan``.
    """
    r = pos - pos[primary]
    v = vel - vel[primary]
    mu = G * (mass[primary] + mass)
    out = state_to_elements(r, v, mu)
    for arr in out.values():
        arr[primary] = np.nan
    return out

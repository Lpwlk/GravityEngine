"""Ready-made initial conditions.

Each preset returns a :class:`Scenario`: a list of bodies plus suggested
simulation defaults (time step, duration, G, ...) that a config file can
override. Random presets take a ``seed`` for reproducibility.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.state import Body, State
from ..diagnostics.orbits import elements_to_state
from ..units import AU, DAY, G_SI, M_JUPITER, M_SUN, YEAR


@dataclass
class Scenario:
    name: str
    bodies: list[Body]
    defaults: dict[str, Any] = field(default_factory=dict)
    description: str = ""


def _com_frame(bodies: list[Body]) -> list[Body]:
    state = State.from_bodies(bodies)
    state.to_com_frame()
    return state.bodies()


def _orbiting(
    name: str, mass: float, parent: Body, a: float, e: float = 0.0, G: float = G_SI, **angles
) -> Body:
    if "M" not in angles and "nu" not in angles:
        angles["M"] = 0.0
    r, v = elements_to_state(a, e, G * (parent.mass + mass), **angles)
    return Body(name, mass, parent.pos + r, parent.vel + v)


def _random_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _random_perpendicular(rng: np.random.Generator, v: np.ndarray) -> np.ndarray:
    """Random unit vector perpendicular to ``v`` (uniform angle in the orthogonal plane)."""
    v_hat = v / np.linalg.norm(v)
    ref = np.array([1.0, 0.0, 0.0]) if abs(v_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(v_hat, ref)
    u /= np.linalg.norm(u)
    w = np.cross(v_hat, u)
    theta = rng.uniform(0.0, 2.0 * np.pi)
    return np.cos(theta) * u + np.sin(theta) * w


# --------------------------------------------------------------------- presets
def sun_earth() -> Scenario:
    """The Sun and the Earth on its (slightly eccentric) orbit."""
    sun = Body("Sun", M_SUN)
    earth = _orbiting("Earth", 5.9722e24, sun, AU, 0.0167, argp=1.7967674)
    return Scenario(
        "sun_earth",
        _com_frame([sun, earth]),
        {"dt": DAY, "duration": 10 * YEAR, "primary": "Sun"},
        sun_earth.__doc__ or "",
    )


# a [m], e, inc, raan, argp, M [rad], mass [kg]  (approximate J2000 elements)
PLANETS: dict[str, tuple[float, ...]] = {
    "Mercury": (5.790905e10, 0.2056, 0.12217305, 0.84354056, 0.50831305, 3.05018096, 3.3011e23),
    "Venus": (1.08208e11, 0.0067, 0.05924841, 1.33831847, 0.95794632, 0.87443904, 4.8675e24),
    "Earth": (1.495978707e11, 0.0167, 0.0, 0.0, 1.79676742, 6.24006013, 5.9722e24),
    "Mars": (2.279392e11, 0.0934, 0.03223105, 0.86530876, 5.00060073, 0.33730931, 6.4171e23),
    "Jupiter": (7.7834e11, 0.0484, 0.02277655, 1.75436394, 4.77945692, 0.34973661, 1.8982e27),
    "Saturn": (1.426666417e12, 0.0542, 0.0433632, 1.98470128, 5.92345657, 5.53484671, 5.6834e26),
    "Uranus": (2.870658186e12, 0.0472, 0.01349207, 1.29589045, 1.69254797, 2.4825302, 8.681e25),
    "Neptune": (4.498396441e12, 0.0086, 0.03086906, 2.29861654, 4.82180313, 4.47237977, 1.0241e26),
}


def solar_system(planets: list[str] | None = None) -> Scenario:
    """The Sun and the planets from approximate J2000 orbital elements."""
    chosen = list(PLANETS) if planets is None else planets
    unknown = set(chosen) - set(PLANETS)
    if unknown:
        raise ValueError(f"Unknown planets {sorted(unknown)}; choose from {list(PLANETS)}")
    sun = Body("Sun", M_SUN)
    bodies = [sun]
    for name in chosen:
        a, e, inc, raan, argp, M, m = PLANETS[name]
        bodies.append(_orbiting(name, m, sun, a, e, inc=inc, raan=raan, argp=argp, M=M))
    outer = max(PLANETS[n][0] for n in chosen) if chosen else AU
    inner_period = min(
        (2 * np.pi * np.sqrt(PLANETS[n][0] ** 3 / (G_SI * M_SUN)) for n in chosen), default=YEAR
    )
    return Scenario(
        "solar_system",
        _com_frame(bodies),
        {
            "dt": min(DAY, inner_period / 100),
            "duration": max(2 * YEAR, 2 * np.pi * np.sqrt(outer**3 / (G_SI * M_SUN))),
            "primary": "Sun",
            "integrator": "yoshida4",
        },
        solar_system.__doc__ or "",
    )


FIGURE_EIGHT_PERIOD = 6.32591398


def figure_eight() -> Scenario:
    """Chenciner–Montgomery figure-eight choreography (G = m = 1 units)."""
    x1 = np.array([0.97000436, -0.24308753, 0.0])
    v3 = np.array([-0.93240737, -0.86473146, 0.0])
    bodies = [
        Body("A", 1.0, x1, -v3 / 2),
        Body("B", 1.0, -x1, -v3 / 2),
        Body("C", 1.0, np.zeros(3), v3),
    ]
    return Scenario(
        "figure_eight",
        bodies,
        {"G": 1.0, "dt": 1e-3, "duration": FIGURE_EIGHT_PERIOD, "integrator": "yoshida4"},
        figure_eight.__doc__ or "",
    )


def plummer(n: int = 128, seed: int | None = None) -> Scenario:
    """Equal-mass Plummer sphere in Hénon units (G = M = 1, E = -1/4), virialized."""
    if n < 2:
        raise ValueError("n must be >= 2")
    rng = np.random.default_rng(seed)
    a = 3.0 * np.pi / 16.0
    # Radii from the inverted cumulative mass profile, truncated at ~10 a.
    x = rng.uniform(1e-3, 0.995, n)
    r = a / np.sqrt(x ** (-2.0 / 3.0) - 1.0)
    pos = r[:, None] * _random_unit_vectors(rng, n)
    # Speeds by rejection sampling of g(q) = q² (1 - q²)^3.5.
    q = np.empty(n)
    filled = 0
    while filled < n:
        cand = rng.uniform(0.0, 1.0, 4 * n)
        y = rng.uniform(0.0, 0.1, 4 * n)
        ok = cand[y < cand**2 * (1.0 - cand**2) ** 3.5]
        take = min(len(ok), n - filled)
        q[filled : filled + take] = ok[:take]
        filled += take
    v_esc = np.sqrt(2.0) * (1.0 + (r / a) ** 2) ** -0.25 * np.sqrt(1.0 / a)
    vel = (q * v_esc)[:, None] * _random_unit_vectors(rng, n)
    width = len(str(n - 1))
    bodies = [Body(f"star{i:0{width}d}", 1.0 / n, pos[i], vel[i]) for i in range(n)]
    return Scenario(
        "plummer",
        _com_frame(bodies),
        {
            "G": 1.0,
            "dt": 1.0 / 256,
            "duration": 10.0,
            "softening": 4.0 / n,
            "escape_radius": 20.0,
        },
        plummer.__doc__ or "",
    )


def star_field(
    n: int = 16,
    star_mass: float = 1e30,
    extent: float = 1e12,
    mass: float = 1e23,
    speed_spread: float = 100.0,
    drift: tuple[float, float, float] = (0.0, 0.0, 1000.0),
    seed: int | None = None,
) -> Scenario:
    """A star with ``n`` light bodies scattered in a cube, on random perpendicular velocities.

    Each body's speed is drawn between v_circ / ``speed_spread`` and v_circ, along a
    random direction perpendicular to its position. The whole system drifts by ``drift``.
    """
    rng = np.random.default_rng(seed)
    bodies = [Body("Star", star_mass, (0, 0, 0), drift)]
    for i in range(n):
        pos = rng.uniform(-extent, extent, 3)
        v_circ = np.sqrt(G_SI * star_mass / np.linalg.norm(pos))
        speed = rng.uniform(v_circ / speed_spread, v_circ)
        vel = speed * _random_perpendicular(rng, pos) + np.asarray(drift)
        bodies.append(Body(f"Body {i}", abs(rng.normal(mass, mass / 10)), pos, vel))
    return Scenario(
        "star_field",
        bodies,
        {"dt": DAY, "duration": 5000 * DAY, "escape_radius": 3e14, "primary": "Star"},
        star_field.__doc__ or "",
    )


def ring_clusters(
    n_clusters: int = 5,
    per_cluster: int = 3,
    radius: float = 1e11,
    spread: float = 2e9,
    star_mass: float = 1e30,
    mass: float = 1e24,
    velocity_spread: float = 0.02,
    seed: int | None = None,
) -> Scenario:
    """Small clusters evenly spaced on a circular orbit around a star.

    Cluster centres move at the circular speed; bodies are scattered by ``spread``
    (m, Gaussian) with a fractional velocity dispersion ``velocity_spread``.
    """
    rng = np.random.default_rng(seed)
    star = Body("Star", star_mass)
    v_circ = np.sqrt(G_SI * star_mass / radius)
    bodies = [star]
    for c in range(n_clusters):
        theta = 2 * np.pi * c / n_clusters
        center = radius * np.array([np.cos(theta), np.sin(theta), 0.0])
        center_vel = v_circ * np.array([-np.sin(theta), np.cos(theta), 0.0])
        for k in range(per_cluster):
            bodies.append(
                Body(
                    f"C{c}.{k}",
                    abs(rng.normal(mass, mass / 10)),
                    center + rng.normal(0.0, spread, 3),
                    center_vel * (1 + rng.normal(0.0, velocity_spread, 3)),
                )
            )
    return Scenario(
        "ring_clusters",
        _com_frame(bodies),
        {"dt": DAY / 2, "duration": 2 * YEAR, "primary": "Star", "softening": 1e6},
        ring_clusters.__doc__ or "",
    )


def trojans(per_point: int = 5, seed: int | None = None) -> Scenario:
    """Sun, Jupiter and massless asteroids librating around the L4/L5 points."""
    rng = np.random.default_rng(seed)
    sun = Body("Sun", M_SUN)
    a_j = 5.2044 * AU
    jupiter = _orbiting("Jupiter", M_JUPITER, sun, a_j)
    bodies = [sun, jupiter]
    for label, offset in (("L4", np.pi / 3), ("L5", -np.pi / 3)):
        for k in range(per_point):
            a = a_j * (1 + rng.normal(0.0, 0.005))
            nu = offset + np.deg2rad(rng.normal(0.0, 2.0))
            bodies.append(_orbiting(f"{label}-{k}", 0.0, sun, a, nu=nu))
    return Scenario(
        "trojans",
        _com_frame(bodies),
        {"dt": 5 * DAY, "duration": 150 * YEAR, "primary": "Sun", "integrator": "yoshida4"},
        trojans.__doc__ or "",
    )


PRESETS: dict[str, Callable[..., Scenario]] = {
    f.__name__: f
    for f in (sun_earth, solar_system, figure_eight, plummer, star_field, ring_clusters, trojans)
}


def get_preset(name: str, **options: Any) -> Scenario:
    try:
        factory = PRESETS[name]
    except KeyError:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(PRESETS)}") from None
    accepted = inspect.signature(factory).parameters
    unknown = set(options) - set(accepted)
    if unknown:
        raise ValueError(
            f"Preset {name!r} does not accept {sorted(unknown)}; options: {list(accepted)}"
        )
    return factory(**options)

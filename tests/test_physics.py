import numpy as np
import pytest

from gravity_engine.core import (
    INTEGRATORS,
    Body,
    SimParams,
    Simulation,
    State,
    accelerations,
    accelerations_and_potential,
)
from gravity_engine.diagnostics import (
    elements_to_state,
    kinetic_energy,
    potential_energy,
    solve_kepler,
    state_to_elements,
)
from gravity_engine.scenarios import get_preset
from gravity_engine.scenarios.presets import FIGURE_EIGHT_PERIOD
from gravity_engine.units import AU, DAY, G_SI, M_SUN, YEAR, parse_quantity


# ----------------------------------------------------------------------- units
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1 AU", AU),
        ("2 d", 2 * DAY),
        ("30 km/s", 3e4),
        ("1 Msun", M_SUN),
        ("180 deg", np.pi),
        (5, 5.0),
        ("1e3", 1e3),
        ("1 yr", YEAR),
    ],
)
def test_parse_quantity(text, expected):
    assert parse_quantity(text) == pytest.approx(expected)


def test_parse_quantity_rejects_unknown_unit():
    with pytest.raises(ValueError, match="Unknown unit"):
        parse_quantity("3 furlongs")


# ---------------------------------------------------------------------- forces
def test_two_body_acceleration_matches_newton():
    pos = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    mass = np.array([3.0, 5.0])
    acc = accelerations(pos, mass, G=1.0)
    np.testing.assert_allclose(acc, [[5 / 4, 0, 0], [-3 / 4, 0, 0]])


def test_forces_obey_newtons_third_law_and_potential_is_pairwise():
    rng = np.random.default_rng(0)
    pos, mass = rng.normal(size=(20, 3)), rng.uniform(1, 2, 20)
    acc, phi = accelerations_and_potential(pos, mass, G=1.0, softening=0.01)
    np.testing.assert_allclose(mass @ acc, 0.0, atol=1e-12)
    U = potential_energy(mass, phi).sum()
    i, j = np.triu_indices(20, 1)
    r = np.sqrt(((pos[i] - pos[j]) ** 2).sum(1) + 0.01**2)
    assert U == pytest.approx(-(mass[i] * mass[j] / r).sum())


def test_inactive_bodies_exert_no_force():
    pos = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    mass = np.ones(3)
    acc = accelerations(pos, mass, 1.0, active=np.array([True, True, False]))
    np.testing.assert_allclose(acc[0], [1, 0, 0])


# -------------------------------------------------------------------- orbits
def test_elements_round_trip():
    mu = G_SI * M_SUN
    el = {"a": 2.3 * AU, "e": 0.4, "inc": 0.3, "raan": 1.2, "argp": 2.5}
    r, v = elements_to_state(mu=mu, nu=0.7, **el)
    out = state_to_elements(r, v, mu)
    for key, value in el.items():
        assert out[key] == pytest.approx(value, rel=1e-10), key
    assert out["nu"] == pytest.approx(0.7, rel=1e-10)
    assert out["period"] == pytest.approx(2 * np.pi * np.sqrt(el["a"] ** 3 / mu))


def test_elements_degenerate_circular_equatorial():
    r, v = elements_to_state(AU, 0.0, G_SI * M_SUN, nu=1.0)
    out = state_to_elements(r, v, G_SI * M_SUN)
    assert out["e"] < 1e-12 and out["inc"] == pytest.approx(0.0)
    assert out["nu"] == pytest.approx(1.0)  # true longitude


def test_unbound_orbit_has_no_period():
    out = state_to_elements([AU, 0, 0], [0, 1e5, 0], G_SI * M_SUN)
    assert out["a"] < 0 and out["e"] > 1 and np.isnan(out["period"])


def test_solve_kepler():
    M, e = np.linspace(0, 6, 13), 0.9
    E = solve_kepler(M, e)
    np.testing.assert_allclose(E - e * np.sin(E), M % (2 * np.pi), atol=1e-12)


# ---------------------------------------------------------------- integrators
def _kepler_sim(integrator: str, steps_per_orbit: int, e: float = 0.5) -> tuple[Simulation, float]:
    r, v = elements_to_state(1.0, e, 1.0, M=0.0)
    sim = Simulation.from_bodies(
        [Body("M", 1.0), Body("m", 0.0, r, v)],
        dt=2 * np.pi / steps_per_orbit,
        G=1.0,
        integrator=integrator,
    )
    return sim, 2 * np.pi


def _energy(sim: Simulation) -> float:
    s, p = sim.state, sim.params
    _, phi = accelerations_and_potential(s.pos, s.mass, p.G, p.softening)
    # test particle: specific energy
    v = s.vel[1] - s.vel[0]
    return 0.5 * v @ v + phi[1]


@pytest.mark.parametrize(("name", "order"), [(n, c.order) for n, c in INTEGRATORS.items()])
def test_convergence_order(name, order):
    # Compare with the analytic Kepler solution at a time that is not a whole period.
    t_end = 0.37 * 2 * np.pi
    exact, _ = elements_to_state(1.0, 0.3, 1.0, M=t_end)
    errors = []
    for n in (200, 400):
        sim, _ = _kepler_sim(name, n, e=0.3)
        sim.set_param("dt", t_end / n)
        sim.step(n)
        errors.append(np.linalg.norm(sim.state.pos[1] - exact))
    measured = np.log2(errors[0] / errors[1])
    assert measured == pytest.approx(order, abs=0.3)


def _energy_envelope(name: str, orbits: int) -> list[float]:
    """Max |ΔE/E| within each orbit (sampled densely, so orbit precession doesn't alias)."""
    sim, _ = _kepler_sim(name, 500)
    e0 = _energy(sim)
    envelope = []
    for _ in range(orbits):
        worst = 0.0
        for _ in range(50):
            sim.step(10)
            worst = max(worst, abs(_energy(sim) / e0 - 1))
        envelope.append(worst)
    return envelope


@pytest.mark.parametrize(("name", "bound"), [("leapfrog", 1e-3), ("yoshida4", 1e-6)])
def test_symplectic_energy_error_is_bounded(name, bound):
    env = _energy_envelope(name, 40)
    assert max(env) < bound
    assert max(env[-10:]) < 1.01 * max(env[:10])  # no secular growth


def test_rk4_energy_drifts_secularly():
    env = _energy_envelope("rk4", 40)
    assert max(env[-10:]) > 2 * max(env[:10])


def test_momentum_conserved_to_round_off():
    scenario = get_preset("plummer", n=32, seed=1)
    sim = Simulation.from_bodies(scenario.bodies, dt=0.01, G=1.0, softening=0.05)
    p0 = sim.state.mass @ sim.state.vel
    sim.step(200)
    np.testing.assert_allclose(sim.state.mass @ sim.state.vel, p0, atol=1e-13)


def test_earth_orbit_period():
    scenario = get_preset("sun_earth")
    sim = Simulation.from_bodies(scenario.bodies, dt=DAY / 4, integrator="yoshida4")
    start = sim.state.pos[1] - sim.state.pos[0]
    steps = round(YEAR / sim.params.dt)
    sim.step(steps)
    rel = sim.state.pos[1] - sim.state.pos[0]
    # ~one anomalistic year: back within a quarter day of travel
    assert np.linalg.norm(rel - start) < 3e4 * DAY / 4


def test_figure_eight_returns_to_start():
    scenario = get_preset("figure_eight")
    sim = Simulation.from_bodies(scenario.bodies, dt=1e-3, G=1.0, integrator="yoshida4")
    start = sim.state.pos.copy()
    sim.step(round(FIGURE_EIGHT_PERIOD / 1e-3))
    assert np.abs(sim.state.pos - start).max() < 1e-3


def test_plummer_is_close_to_virial_equilibrium():
    scenario = get_preset("plummer", n=2000, seed=3)
    s = State.from_bodies(scenario.bodies)
    _, phi = accelerations_and_potential(s.pos, s.mass, 1.0)
    K = kinetic_energy(s.mass, s.vel).sum()
    U = potential_energy(s.mass, phi).sum()
    assert 2 * K / abs(U) == pytest.approx(1.0, abs=0.1)
    assert K + U == pytest.approx(-0.25, abs=0.03)


def test_trojans_stay_near_lagrange_points():
    scenario = get_preset("trojans", per_point=3, seed=0)
    sim = Simulation.from_bodies(scenario.bodies, dt=10 * DAY, integrator="yoshida4")
    sim.step(round(60 * YEAR / sim.params.dt))
    s = sim.state
    jup = s.pos[1] - s.pos[0]
    for k, name in enumerate(s.names):
        if name[:2] in {"L4", "L5"}:
            rel = s.pos[k] - s.pos[0]
            ang = np.degrees(np.arctan2(np.cross(jup, rel)[2], jup @ rel))
            expected = 60 if name.startswith("L4") else -60
            assert abs(ang - expected) < 40, (name, ang)


def test_sim_params_validation():
    with pytest.raises(ValueError):
        SimParams(dt=0)
    with pytest.raises(ValueError):
        SimParams(dt=1, integrator="magic")
    with pytest.raises(ValueError):
        SimParams(dt=1, softening=-1)
    assert SimParams(dt="1 d").dt == DAY

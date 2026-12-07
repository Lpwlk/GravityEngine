import json

import numpy as np
import pytest
import xarray as xr

from gravity_engine.cli import main
from gravity_engine.core import Body, Simulation
from gravity_engine.io import Recorder, load_run, save_run
from gravity_engine.scenarios import apply_overrides, config_from_dict, load_config
from gravity_engine.units import AU, DAY


def _binary(**params) -> Simulation:
    return Simulation.from_bodies(
        [Body("A", 1.0, (-0.5, 0, 0), (0, -0.5, 0)), Body("B", 1.0, (0.5, 0, 0), (0, 0.5, 0))],
        **{"dt": 1e-3, "G": 1.0, **params},
    )


# ------------------------------------------------------------- live control
def test_set_param_logs_event_and_resets_energy_baseline():
    sim = _binary()
    rec = Recorder(every=10)
    sim.run(100, rec)
    sim.set_param("G", 1.5)
    sim.set_param("dt", "0.002")
    sim.set_param("dt", 0.002)  # no-op: no event
    sim.run(100, rec)
    kinds = [e.kind for e in sim.events]
    assert kinds == ["param_change", "param_change"]
    assert sim.events[0].detail == {"name": "G", "old": 1.0, "new": 1.5}
    ds = rec.to_dataset(sim)
    assert set(ds.energy_epoch.values) == {0, 1}
    assert np.abs(ds.dE_rel).max() < 1e-4  # baseline reset, so G change is not "drift"
    assert ds.G.values[-1] == 1.5 and ds.dt.values[-1] == 0.002


def test_unknown_param_rejected():
    with pytest.raises(KeyError):
        _binary().set_param("speed_of_light", 1)


def test_kick_mass_remove_and_dead_bodies_freeze():
    sim = _binary()
    sim.kick("A", [0, 0, 1])
    sim.set_mass("B", 2.0)
    sim.remove_body("B")
    frozen = sim.state.pos[1].copy()
    sim.step(50)
    np.testing.assert_array_equal(sim.state.pos[1], frozen)
    # with B removed, A coasts in a straight line
    np.testing.assert_allclose(sim.state.vel[0], [0, -0.5, 1])
    assert [e.kind for e in sim.events] == ["kick", "mass_change", "body_removed"]
    assert sim.energy_epoch == 3


def test_checkpoint_restore():
    sim = _binary()
    sim.step(10)
    cp = sim.checkpoint()
    sim.step(10)
    after = sim.state.pos.copy()
    sim.restore(cp)
    assert sim.step_count == 10
    sim.step(10)
    np.testing.assert_allclose(sim.state.pos, after)
    assert sim.events[-1].kind == "restore"


def test_escape_detection_and_removal():
    sim = Simulation.from_bodies(
        [
            Body("Star", 1.0),
            Body("Bound", 1e-6, (1, 0, 0), (0, 1, 0)),
            Body("Rogue", 1e-6, (2, 0, 0), (3, 0, 0)),
        ],
        dt=1e-2,
        G=1.0,
        escape_radius=5.0,
        remove_escaped=True,
    )
    sim.step(300)
    escapes = [e for e in sim.events if e.kind == "escape"]
    assert [e.bodies for e in escapes] == [("Rogue",)]
    assert not sim.state.alive[2] and sim.state.alive[1]


def test_close_approach_with_hysteresis():
    sim = Simulation.from_bodies(
        [Body("A", 1.0, (-1, 0.05, 0), (1, 0, 0)), Body("B", 1e-9, (1, -0.05, 0), (-1, 0, 0))],
        dt=1e-3,
        G=1e-6,
        close_approach=0.2,
    )
    sim.step(2000)
    close = [e for e in sim.events if e.kind == "close_approach"]
    assert len(close) == 1 and close[0].bodies == ("A", "B")


# ------------------------------------------------------------ data products
@pytest.fixture
def recorded():
    cfg = config_from_dict(
        {
            "scenario": {"preset": "sun_earth"},
            "simulation": {"steps": 400},
            "output": {"sample_every": 20, "primary": "Sun"},
        }
    )
    sim, rec = cfg.build()
    sim.run(cfg.steps, rec)
    sim.set_param("dt", "2 d")
    sim.run(40, rec)
    return sim, rec


def test_dataset_layout(recorded):
    sim, rec = recorded
    ds = rec.to_dataset(sim)
    assert dict(ds.sizes) == {"time": 23, "body": 2, "axis": 3, "fraction": 3}
    assert list(ds.step.values[:3]) == [0, 20, 40]
    for var in ("pos", "vel", "acc", "E_tot", "dE_rel", "L_tot", "a", "e", "lagrangian_radius"):
        assert var in ds and ds[var].attrs["units"]
    assert ds.a.sel(body="Earth").values[0] == pytest.approx(AU, rel=1e-6)
    assert np.isnan(ds.a.sel(body="Sun")).all()
    assert json.loads(ds.attrs["params_json"])["dt"] == 2 * DAY


def test_save_load_round_trip(tmp_path, recorded):
    sim, rec = recorded
    ds = rec.to_dataset(sim)
    path = save_run(tmp_path / "run", ds, sim.events)
    run = load_run(path)
    xr.testing.assert_identical(run.dataset, ds)
    assert list(run.events.kind) == ["param_change"]
    bodies, system = run.bodies(), run.system()
    assert bodies.index.names == ["time", "body"] and len(bodies) == 23 * 2
    assert {"pos_x", "vel_z", "e", "kinetic_energy"} <= set(bodies.columns)
    assert {"E_tot", "dE_rel", "P_tot_x", "lagrangian_radius_50"} <= set(system.columns)
    assert not any(c.startswith("pos") for c in system.columns)
    with pytest.raises(FileExistsError):
        save_run(path, ds)
    save_run(path, ds, overwrite=True)


def test_overwrite_refuses_foreign_directory(tmp_path, recorded):
    sim, rec = recorded
    (tmp_path / "precious").mkdir()
    with pytest.raises(FileExistsError, match="not a gravity-engine run"):
        save_run(tmp_path / "precious", rec.to_dataset(sim), overwrite=True)


# ------------------------------------------------------------------- config
def test_config_bodies_orbits_and_units(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(
        """
name = "t"
[[bodies]]
name = "Sun"
mass = "1 Msun"
[[bodies]]
name = "Planet"
mass = "1 Mearth"
orbit = { around = "Sun", a = "1 AU", e = 0.1, M = "90 deg" }
[[bodies]]
name = "Probe"
mass = 1
pos = ["2 AU", 0, 0]
vel = [0, "20 km/s", 0]
[simulation]
dt = "1 d"
duration = "10 d"
[output]
primary = "Sun"
"""
    )
    cfg = load_config(path)
    assert cfg.steps == 10 and cfg.params.dt == DAY
    assert [b.name for b in cfg.bodies] == ["Sun", "Planet", "Probe"]
    assert np.linalg.norm(cfg.bodies[1].pos) == pytest.approx(AU * (1 + 0.1 * 0.1), rel=1e-2)
    assert cfg.bodies[2].vel[1] == 2e4


def test_config_errors():
    with pytest.raises(ValueError, match="Unknown \\[simulation\\] keys"):
        config_from_dict({"scenario": {"preset": "sun_earth"}, "simulation": {"dtt": 1}})
    with pytest.raises(ValueError, match="not both"):
        config_from_dict(
            {"scenario": {"preset": "sun_earth"}, "simulation": {"steps": 1, "duration": 1}}
        )
    with pytest.raises(ValueError, match="earlier body"):
        config_from_dict(
            {
                "bodies": [{"name": "x", "mass": 1, "orbit": {"around": "nope", "a": 1}}],
                "simulation": {"dt": 1, "steps": 1},
            }
        )


def test_seed_makes_presets_reproducible():
    a = config_from_dict({"seed": 5, "scenario": {"preset": "plummer", "options": {"n": 8}}})
    b = config_from_dict({"seed": 5, "scenario": {"preset": "plummer", "options": {"n": 8}}})
    np.testing.assert_array_equal(a.bodies[3].pos, b.bodies[3].pos)


def test_overrides():
    data = apply_overrides({"simulation": {"dt": 1}}, {"simulation.dt": 2, "output.primary": "X"})
    assert data == {"simulation": {"dt": 2}, "output": {"primary": "X"}}


# ---------------------------------------------------------------------- CLI
def test_cli_run_info(tmp_path, capsys):
    out = tmp_path / "run"
    code = main(
        [
            "run",
            "--preset",
            "figure_eight",
            "-q",
            "-o",
            str(out),
            "--set",
            "simulation.duration=0.5",
            "--set",
            "output.sample_every=50",
        ]
    )
    assert code == 0
    assert (out / "manifest.json").exists() and (out / "config.json").exists()
    assert main(["info", str(out)]) == 0
    assert "figure" not in capsys.readouterr().err
    assert main(["run", "--preset", "figure_eight", "-q", "-o", str(out)]) == 2  # exists


def test_cli_plot(tmp_path):
    pytest.importorskip("plotly")
    out = tmp_path / "run"
    main(["run", "--preset", "sun_earth", "-q", "-o", str(out), "--set", "simulation.steps=50"])
    assert main(["plot", str(out), "--frames", "10"]) == 0
    assert (out / "trajectories.html").stat().st_size > 1000

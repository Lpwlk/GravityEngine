# GravityEngine

A vectorized N-body gravity simulator that records **structured, labelled run data**:
positions, energies, momenta, orbital elements, cluster statistics and an event log.
You can graph that data directly or load it into pandas, xarray, DuckDB or a spreadsheet.

- **Physics**: direct-summation Newtonian gravity in numpy, with Plummer softening and
  four integrators (symplectic Euler, leapfrog, 4th-order Yoshida, RK4).
- **Stepper API**: a `Simulation` advances one step at a time. Between steps you can
  change parameters (G, dt, softening, integrator…), edit bodies (mass, kicks,
  removal), and take or restore checkpoints. Every change is logged as an event.
- **Diagnostics**: per-body energies, angular momentum and osculating orbital elements.
  System-wide: energy and angular-momentum drift, virial ratio, centre of mass,
  Lagrangian radii, minimum separation and bound-body count.
- **Data**: one `xarray.Dataset` per run (`time × body × axis`), saved as Zarr, plus
  tidy Parquet tables and an event log.
- **Scenarios**: presets (Solar System, figure-eight, Plummer sphere, Trojans…) and
  TOML configs with unit strings (`"1.5 AU"`, `"30 km/s"`, `"10 yr"`).

## Install

```bash
uv sync --extra viz          # or: pip install -e ".[viz]"
```

Requires Python ≥ 3.11. The `viz` extra (Plotly) is only needed for `gravity plot`.

## Quick start

```bash
gravity presets                                   # list built-in scenarios
gravity run examples/inner_solar_system.toml      # run a config → runs/<name>-<timestamp>/
gravity run --preset figure_eight -s simulation.duration=12.65
gravity run examples/plummer_cluster.toml -s seed=1 -s scenario.options.n=512
gravity info runs/inner-solar-system-…            # summary, final state, event log
gravity plot runs/inner-solar-system-… --frame Sun --show   # animated 3D view (HTML)
```

From Python:

```python
import gravity_engine as ge

cfg = ge.load_config("examples/inner_solar_system.toml")
sim, rec = cfg.build()
sim.run(cfg.steps, rec)

sim.set_param("dt", "1 d")            # live change, logged as an event
sim.kick("Probe", [0, 500, 0])        # Δv in m/s
sim.run(1000, rec)

ds = rec.to_dataset(sim)              # xarray.Dataset
ds.dE_rel.plot()                      # energy drift
ds.e.sel(body="Mars").plot()          # Mars' eccentricity over time
ge.save_run("runs/demo", ds, sim.events)

run = ge.load_run("runs/demo")
run.bodies()    # pandas, one row per (time, body)
run.system()    # pandas, one row per time
run.events      # pandas event log
```

## Run data

A run directory contains:

| file | content |
|---|---|
| `dataset.zarr/` | the full Dataset (source of truth) |
| `bodies.parquet` | long table indexed by `(time, body)` |
| `system.parquet` | table indexed by `time` |
| `events.parquet` | `step, time, kind, bodies, detail` (JSON) |
| `config.json` | the resolved configuration |
| `manifest.json` | summary and file list |

Dataset variables (SI units; each variable carries `units` and `long_name` attributes):

| group | variables | dims |
|---|---|---|
| state | `pos`, `vel`, `acc` | time, body, axis |
| | `mass`, `alive` | time, body |
| energy | `kinetic_energy`, `potential_energy` (½mφ, so per-body values sum to U), `bound` | time, body |
| | `E_kin`, `E_pot`, `E_tot`, `dE_rel` | time |
| momentum | `angular_momentum` (about centre of mass) | time, body, axis |
| | `P_tot`, `L_tot`, `com_pos`, `com_vel` | time, axis |
| | `dL_rel` = \|L − L₀\| / Σ\|Lᵢ\| | time |
| orbits (when `primary` is set) | `a`, `e`, `inc`, `raan`, `argp`, `nu`, `period`, `specific_energy` | time, body |
| structure | `virial_ratio`, `min_separation`, `n_alive`, `n_bound` | time |
| | `lagrangian_radius` | time, fraction |
| run | `G`, `softening`, `dt`, `energy_epoch`, `wall_time_per_step` | time |

**Drift baselines.** `dE_rel` and `dL_rel` are measured from the start of the current
*energy epoch*. The epoch increments whenever energy is changed on purpose (G,
softening, a mass, a kick, a removal, a restore). So these columns always measure
integration error, never your edits.

Event kinds: `param_change`, `mass_change`, `kick`, `body_removed`, `escape` (beyond
`escape_radius` from the centre of mass with positive energy), `close_approach` (below
`close_approach`, re-armed once the pair separates past 1.5× that distance), `restore`.

## Configuration

See [`examples/`](examples/) and the docstring of
[`scenarios/config.py`](src/gravity_engine/scenarios/config.py). Outline:

```toml
name = "my-run"
seed = 42

[scenario]
preset = "solar_system"                      # optional
options = { planets = ["Earth", "Mars"] }

[[bodies]]                                   # appended after the preset's bodies
name = "Comet"
mass = 1e14
orbit = { around = "Sun", a = "3 AU", e = 0.8, inc = "20 deg", M = "180 deg" }

[simulation]                                 # dt, duration | steps, G, softening, integrator, com_frame
dt = "0.5 d"
duration = "4 yr"
integrator = "yoshida4"

[events]                                     # escape_radius, remove_escaped, close_approach, check_every
escape_radius = "50 AU"

[output]                                     # sample_every, primary, store_acc
sample_every = 4
primary = "Sun"
```

Precedence: preset defaults < config file < `--set key=value` overrides.

### Integrators

| name | order | symplectic | force evaluations / step | use for |
|---|---|---|---|---|
| `euler` | 1 | yes | 1 | comparison only |
| `leapfrog` | 2 | yes | 1 | default; clusters, long runs |
| `yoshida4` | 4 | yes | 3 | planetary systems, precise long runs |
| `rk4` | 4 | no | 4 | short, accurate runs (energy drifts over time) |

## Layout

```
src/gravity_engine/
  core/         state, forces, integrators, simulation (stepper, events, checkpoints)
  diagnostics/  conservation, orbits (elements ↔ state, Kepler solver), structure
  io/           recorder (→ xarray), storage (Zarr / Parquet)
  scenarios/    presets, TOML config
  views/        Plotly 3D trajectories
  cli.py        `gravity` command
tests/          physics and runtime tests (pytest)
```

## Development

```bash
uv run pytest
uv run ruff check src tests && uv run ruff format src tests
```

The test suite checks:
- Newton's third law and the pairwise potential energy.
- Elements ↔ state round trips.
- Each integrator's convergence order against the analytic Kepler solution.
- Bounded energy error for the symplectic integrators, and secular drift for RK4.
- Momentum conservation to round-off.
- Earth's orbital period, figure-eight periodicity, Plummer virial equilibrium and
  Trojan stability.
- Events, live parameter changes and checkpoints.
- Storage round trips, config parsing and the CLI.

## Roadmap

- **Views**: a quad view (XY/XZ/YZ + 3D) with frame switching (centre of mass,
  body-centred, co-rotating), a conservation panel, orbital-element and phase-space
  plots, a potential map, a pairwise-distance heatmap, Lagrangian radii, and
  GIF/MP4 export.
- **Live control**: a registry of typed parameters plus a controller loop, and a Dash
  app with sliders, play/pause/step and rewind, all built on `Simulation.set_param`
  and checkpoints.
- **Scale**: adaptive time steps, collisions and mergers, numba or Barnes–Hut for
  large N.

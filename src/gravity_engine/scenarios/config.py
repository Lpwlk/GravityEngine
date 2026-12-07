"""TOML run configuration.

Example::

    name = "inner-planets"
    seed = 42

    [scenario]
    preset = "solar_system"           # optional; bodies below are appended
    options = { planets = ["Mercury", "Venus", "Earth", "Mars"] }

    [[bodies]]
    name = "Comet"
    mass = 1e14
    orbit = { around = "Sun", a = "3 AU", e = 0.8, inc = "20 deg", M = "180 deg" }

    [[bodies]]
    name = "Probe"
    mass = 1000
    pos = ["1.2 AU", 0, 0]
    vel = [0, "25 km/s", 0]

    [simulation]                      # any SimParams field, plus duration/steps
    dt = "0.5 d"
    duration = "4 yr"                 # or: steps = 2922
    integrator = "yoshida4"
    softening = "0 m"
    com_frame = true                  # shift to centre-of-mass frame at t = 0

    [events]
    escape_radius = "50 AU"
    close_approach = "0.01 AU"

    [output]
    sample_every = 4
    primary = "Sun"

Values accept unit strings (see :mod:`gravity_engine.units`). Preset defaults
apply first and are overridden by the file, then by ``overrides``.
"""

from __future__ import annotations

import copy
import inspect
import math
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from ..core.simulation import SimParams, Simulation
from ..core.state import Body, State
from ..diagnostics.orbits import elements_to_state
from ..io.recorder import Recorder
from ..units import G_SI, parse_quantity, parse_vector
from .presets import PRESETS, Scenario, get_preset

_PARAM_KEYS = {f.name for f in fields(SimParams)}
_SECTIONS = {
    "simulation": _PARAM_KEYS | {"duration", "steps", "com_frame"},
    "events": {"escape_radius", "remove_escaped", "close_approach", "check_every"},
    "output": {"sample_every", "primary", "store_acc"},
}
_ORBIT_ANGLES = ("inc", "raan", "argp", "M", "nu")


@dataclass
class RunConfig:
    name: str
    bodies: list[Body]
    params: SimParams
    steps: int
    sample_every: int = 1
    primary: str | None = None
    com_frame: bool = False
    store_acc: bool = True
    seed: int | None = None
    source: dict[str, Any] = field(default_factory=dict)

    def build(self) -> tuple[Simulation, Recorder]:
        state = State.from_bodies(self.bodies)
        if self.com_frame:
            state.to_com_frame()
        metadata = {"scenario": self.name, "seed": self.seed, "config": self.source}
        sim = Simulation(state, self.params, metadata)
        recorder = Recorder(self.sample_every, self.primary, store_acc=self.store_acc)
        return sim, recorder


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    data.setdefault("name", Path(path).stem)
    return config_from_dict(data, overrides)


def apply_overrides(data: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply dotted-key overrides such as ``{"simulation.dt": "2 d"}`` to a raw config."""
    out = copy.deepcopy(data)
    for key, value in overrides.items():
        *parents, leaf = key.split(".")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot override {key!r}: {part!r} is not a table")
        node[leaf] = value
    return out


def config_from_dict(data: dict[str, Any], overrides: dict[str, Any] | None = None) -> RunConfig:
    if overrides:
        data = apply_overrides(data, overrides)
    unknown_top = set(data) - {"name", "seed", "scenario", "bodies", *_SECTIONS}
    if unknown_top:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown_top)}")
    seed = data.get("seed")

    # 1. Scenario: optional preset, then explicit bodies.
    scenario_cfg = dict(data.get("scenario", {}))
    preset = scenario_cfg.pop("preset", None)
    options = dict(scenario_cfg.pop("options", {}))
    if scenario_cfg:
        raise ValueError(f"Unknown [scenario] keys: {sorted(scenario_cfg)}")
    if preset is not None:
        factory = PRESETS.get(preset)
        if seed is not None and factory and "seed" in inspect.signature(factory).parameters:
            options.setdefault("seed", seed)
        scenario = get_preset(preset, **options)
    else:
        scenario = Scenario(str(data.get("name", "custom")), [])

    # 2. Settings: preset defaults < config sections.
    settings: dict[str, Any] = dict(scenario.defaults)
    for section, allowed in _SECTIONS.items():
        values = data.get(section, {})
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown [{section}] keys: {sorted(unknown)}")
        settings.update(values)

    if {"steps", "duration"} <= set(data.get("simulation", {})):
        raise ValueError("Give either [simulation] steps or duration, not both")
    G = parse_quantity(settings.get("G", G_SI))
    bodies = list(scenario.bodies)
    for spec in data.get("bodies", []):
        bodies.append(_body_from_spec(spec, bodies, G))
    if not bodies:
        raise ValueError("No bodies: give a [scenario] preset and/or [[bodies]] entries")

    params = SimParams(**{k: v for k, v in settings.items() if k in _PARAM_KEYS and k != "G"}, G=G)
    steps = _resolve_steps(settings, params.dt)

    return RunConfig(
        name=str(data.get("name", scenario.name)),
        bodies=bodies,
        params=params,
        steps=steps,
        sample_every=int(settings.get("sample_every", 1)),
        primary=settings.get("primary"),
        com_frame=bool(settings.get("com_frame", False)),
        store_acc=bool(settings.get("store_acc", True)),
        seed=seed,
        source=data,
    )


def _resolve_steps(settings: dict[str, Any], dt: float) -> int:
    has_steps = "steps" in settings
    if has_steps:  # an explicit step count wins over a preset's default duration
        steps = int(settings["steps"])
    elif "duration" in settings:
        steps = math.ceil(abs(parse_quantity(settings["duration"]) / dt) - 1e-9)
    else:
        raise ValueError("Give [simulation] steps or duration")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    return steps


def _body_from_spec(spec: dict[str, Any], existing: list[Body], G: float) -> Body:
    spec = dict(spec)
    try:
        name = str(spec.pop("name"))
        mass = parse_quantity(spec.pop("mass"))
    except KeyError as exc:
        raise ValueError(f"Body entry {spec} needs a {exc.args[0]!r}") from None
    orbit = spec.pop("orbit", None)
    pos = spec.pop("pos", None)
    vel = spec.pop("vel", None)
    if spec:
        raise ValueError(f"Body {name!r}: unknown keys {sorted(spec)}")

    if orbit is None:
        return Body(name, mass, parse_vector(pos or (0, 0, 0)), parse_vector(vel or (0, 0, 0)))
    if pos is not None or vel is not None:
        raise ValueError(f"Body {name!r}: give either pos/vel or orbit, not both")

    orbit = dict(orbit)
    around = orbit.pop("around", None)
    parents = {b.name: b for b in existing}
    if around not in parents:
        raise ValueError(f"Body {name!r}: orbit.around must name an earlier body, got {around!r}")
    parent = parents[around]
    a = parse_quantity(orbit.pop("a"))
    e = float(orbit.pop("e", 0.0))
    angles = {k: parse_quantity(orbit.pop(k)) for k in _ORBIT_ANGLES if k in orbit}
    if orbit:
        raise ValueError(f"Body {name!r}: unknown orbit keys {sorted(orbit)}")
    if "M" not in angles and "nu" not in angles:
        angles["M"] = 0.0
    r, v = elements_to_state(a, e, G * (parent.mass + mass), **angles)
    return Body(name, mass, parent.pos + r, parent.vel + v)


def run_config(cfg: RunConfig, progress=None) -> tuple[Simulation, Recorder]:
    """Build and run a configuration; returns the finished simulation and its recorder."""
    sim, recorder = cfg.build()
    sim.run(cfg.steps, recorder, progress)
    return sim, recorder

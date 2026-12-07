"""The simulation stepper.

:class:`Simulation` owns a :class:`State`, a set of :class:`SimParams` and an
integrator. It advances one step at a time (:meth:`Simulation.step`) so that a
driver — a batch run, a CLI, or a live UI — can sample data, change parameters
or edit bodies between steps. Every such change is appended to
:attr:`Simulation.events`, which keeps runs with runtime tweaks traceable.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from ..units import G_SI, parse_quantity
from .forces import accelerations, pairwise_distances
from .integrators import INTEGRATORS, get_integrator
from .state import Body, FloatArray, State

if TYPE_CHECKING:
    from ..io.recorder import Recorder


@dataclass
class SimParams:
    """Tunable simulation parameters (all SI).

    Attributes:
        dt: Time step in seconds (may be negative to integrate backwards).
        G: Gravitational constant.
        softening: Plummer softening length ε; removes the 1/r² singularity.
        integrator: One of ``euler``, ``leapfrog``, ``yoshida4``, ``rk4``.
        escape_radius: Distance from the centre of mass beyond which a body with
            positive energy is flagged as escaped. ``None`` disables detection.
        remove_escaped: Remove escaped bodies from the force calculation.
        close_approach: Separation below which a ``close_approach`` event is
            logged. ``None`` disables detection.
        check_every: Run event detection every this many steps.
    """

    dt: float
    G: float = G_SI
    softening: float = 0.0
    integrator: str = "leapfrog"
    escape_radius: float | None = None
    remove_escaped: bool = False
    close_approach: float | None = None
    check_every: int = 1

    def __post_init__(self) -> None:
        for f in fields(self):
            setattr(self, f.name, _validate(f.name, getattr(self, f.name)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Parameters whose change alters the system energy (resets the drift baseline).
_ENERGY_PARAMS = {"G", "softening"}


def _validate(name: str, value: Any) -> Any:
    if name in {"dt", "G", "softening", "escape_radius", "close_approach"}:
        if value is None:
            if name in {"escape_radius", "close_approach"}:
                return None
            raise ValueError(f"{name} cannot be None")
        value = parse_quantity(value)
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if name == "dt" and value == 0:
            raise ValueError("dt must be non-zero")
        if name in {"G", "softening"} and value < 0:
            raise ValueError(f"{name} must be >= 0")
        if name in {"escape_radius", "close_approach"} and value <= 0:
            raise ValueError(f"{name} must be > 0 (or None to disable)")
        return value
    if name == "integrator":
        get_integrator(value)  # raises on unknown names
        return str(value).lower()
    if name == "remove_escaped":
        return bool(value)
    if name == "check_every":
        value = int(value)
        if value < 1:
            raise ValueError("check_every must be >= 1")
        return value
    raise KeyError(f"Unknown parameter {name!r}")


@dataclass(frozen=True)
class Event:
    """Something notable that happened during a run."""

    step: int
    t: float
    kind: str
    bodies: tuple[str, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Checkpoint:
    state: State
    params: SimParams
    step_count: int
    energy_epoch: int
    escaped: frozenset[int]
    close_pairs: frozenset[tuple[int, int]]


class Simulation:
    def __init__(self, state: State, params: SimParams, metadata: dict[str, Any] | None = None):
        self.state = state.copy()
        self.params = copy.copy(params)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.step_count = 0
        self.events: list[Event] = []
        self.energy_epoch = 0
        self.wall_time = 0.0
        self._integrator = get_integrator(self.params.integrator)
        self._escaped: set[int] = set()
        self._close_pairs: set[tuple[int, int]] = set()

    @classmethod
    def from_bodies(cls, bodies: Sequence[Body], **params: Any) -> Simulation:
        return cls(State.from_bodies(bodies), SimParams(**params))

    # ------------------------------------------------------------------ physics
    def accel(self, pos: FloatArray) -> FloatArray:
        s, p = self.state, self.params
        return accelerations(pos, s.mass, p.G, p.softening, s.alive)

    def step(self, n: int = 1) -> list[Event]:
        """Advance ``n`` steps. Returns the events raised during these steps."""
        first_new = len(self.events)
        s, p = self.state, self.params
        for _ in range(n):
            t0 = time.perf_counter()
            pos, vel = self._integrator.step(s.pos, s.vel, p.dt, self.accel)
            dead = ~s.alive
            if dead.any():
                pos[dead] = s.pos[dead]
                vel[dead] = s.vel[dead]
            s.pos, s.vel = pos, vel
            s.t += p.dt
            self.step_count += 1
            if self.step_count % p.check_every == 0:
                self._detect_events()
            self.wall_time += time.perf_counter() - t0
        return self.events[first_new:]

    def run(
        self,
        n_steps: int,
        recorder: Recorder | None = None,
        progress: Callable[[int], None] | None = None,
    ) -> None:
        """Advance ``n_steps``, letting ``recorder`` sample and calling ``progress(1)`` per step."""
        if recorder is not None:
            recorder.maybe_sample(self)
        for _ in range(n_steps):
            self.step()
            if recorder is not None:
                recorder.maybe_sample(self)
            if progress is not None:
                progress(1)

    # ------------------------------------------------------------- live control
    def set_param(self, name: str, value: Any) -> None:
        """Change a parameter between steps; logged as a ``param_change`` event."""
        if name not in {f.name for f in fields(SimParams)}:
            raise KeyError(f"Unknown parameter {name!r}")
        new = _validate(name, value)
        old = getattr(self.params, name)
        if new == old:
            return
        setattr(self.params, name, new)
        if name == "integrator":
            self._integrator = get_integrator(new)
        self._integrator.reset()
        if name in _ENERGY_PARAMS:
            self.energy_epoch += 1
        self._log("param_change", detail={"name": name, "old": old, "new": new})

    def set_mass(self, body: str, mass: float | str) -> None:
        i = self.state.index(body)
        mass = parse_quantity(mass)
        if mass < 0 or not np.isfinite(mass):
            raise ValueError("mass must be finite and >= 0")
        old = float(self.state.mass[i])
        self.state.mass[i] = mass
        self._integrator.reset()
        self.energy_epoch += 1
        self._log("mass_change", (body,), {"old": old, "new": mass})

    def kick(self, body: str, dv: ArrayLike) -> None:
        """Add ``dv`` (m/s, 3-vector) to a body's velocity."""
        i = self.state.index(body)
        dv = np.asarray(dv, dtype=np.float64).reshape(3)
        self.state.vel[i] += dv
        self._integrator.reset()
        self.energy_epoch += 1
        self._log("kick", (body,), {"dv": dv.tolist()})

    def remove_body(self, body: str, reason: str = "user") -> None:
        i = self.state.index(body)
        if not self.state.alive[i]:
            return
        self.state.alive[i] = False
        self._integrator.reset()
        self.energy_epoch += 1
        self._log("body_removed", (body,), {"reason": reason})

    def checkpoint(self) -> Checkpoint:
        return Checkpoint(
            state=self.state.copy(),
            params=copy.copy(self.params),
            step_count=self.step_count,
            energy_epoch=self.energy_epoch,
            escaped=frozenset(self._escaped),
            close_pairs=frozenset(self._close_pairs),
        )

    def restore(self, cp: Checkpoint) -> None:
        """Rewind to a checkpoint. The event log is kept and a ``restore`` event added."""
        self.state = cp.state.copy()
        self.params = copy.copy(cp.params)
        self.step_count = cp.step_count
        self.energy_epoch = cp.energy_epoch + 1
        self._escaped = set(cp.escaped)
        self._close_pairs = set(cp.close_pairs)
        self._integrator = get_integrator(self.params.integrator)
        self._log("restore", detail={"to_step": cp.step_count})

    # ------------------------------------------------------------------- events
    def _log(self, kind: str, bodies: tuple[str, ...] = (), detail: dict | None = None) -> None:
        self.events.append(Event(self.step_count, self.state.t, kind, bodies, detail or {}))

    def _detect_events(self) -> None:
        p = self.params
        if p.escape_radius is not None:
            self._detect_escapes(p.escape_radius)
        if p.close_approach is not None:
            self._detect_close_approaches(p.close_approach)

    def _detect_escapes(self, radius: float) -> None:
        s, p = self.state, self.params
        com, com_v = s.com_pos(), s.com_vel()
        dist = np.linalg.norm(s.pos - com, axis=1)
        candidates = [
            i for i in np.flatnonzero(s.alive & (dist > radius)) if int(i) not in self._escaped
        ]
        if not candidates:
            return
        m = s.active_mass
        for i in candidates:
            d = s.pos - s.pos[i]
            r = np.sqrt(np.einsum("ij,ij->i", d, d) + p.softening**2)
            r[i] = np.inf
            phi = -p.G * float(np.sum(m / r))
            v = s.vel[i] - com_v
            energy = 0.5 * float(v @ v) + phi
            if energy >= 0:
                self._escaped.add(int(i))
                name = s.names[i]
                self._log(
                    "escape",
                    (name,),
                    {"distance": float(dist[i]), "specific_energy": energy},
                )
                if p.remove_escaped:
                    self.remove_body(name, reason="escaped")

    def _detect_close_approaches(self, threshold: float) -> None:
        s = self.state
        alive = np.flatnonzero(s.alive)
        if len(alive) < 2:
            return
        r = pairwise_distances(s.pos[alive])
        ii, jj = np.nonzero(np.triu(r < threshold, k=1))
        current = {(int(alive[i]), int(alive[j])) for i, j in zip(ii, jj, strict=True)}
        for i, j in sorted(current - self._close_pairs):
            local_i, local_j = np.searchsorted(alive, [i, j])
            self._log(
                "close_approach",
                (s.names[i], s.names[j]),
                {"distance": float(r[local_i, local_j])},
            )
        # Hysteresis: a pair re-arms once it separates beyond 1.5x the threshold.
        still_close = set()
        for i, j in self._close_pairs | current:
            if s.alive[i] and s.alive[j] and np.linalg.norm(s.pos[i] - s.pos[j]) < 1.5 * threshold:
                still_close.add((i, j))
        self._close_pairs = still_close


__all__ = ["INTEGRATORS", "Checkpoint", "Event", "SimParams", "Simulation"]

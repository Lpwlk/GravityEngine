"""Sample a running :class:`~gravity_engine.core.Simulation` into an xarray Dataset.

Layout (dimensions ``time × body × axis``, plus ``fraction`` for Lagrangian radii):

* per body: ``pos``, ``vel``, ``acc``, ``mass``, ``alive``, ``bound``,
  ``kinetic_energy``, ``potential_energy``, ``angular_momentum`` and, when a
  primary is set, osculating elements ``a``, ``e``, ``inc``, ``raan``, ``argp``,
  ``nu``, ``period``, ``specific_energy``;
* system: ``E_kin``, ``E_pot``, ``E_tot``, ``dE_rel``, ``P_tot``, ``L_tot``,
  ``dL_rel``, ``com_pos``, ``com_vel``, ``virial_ratio``, ``min_separation``,
  ``lagrangian_radius``, ``n_alive``, ``n_bound``;
* run parameters over time: ``G``, ``softening``, ``dt``, ``energy_epoch``,
  ``wall_time_per_step``.

Energy and angular-momentum drift baselines reset whenever the simulation's
``energy_epoch`` changes (a runtime change of G, softening, mass, a kick...), so
``dE_rel`` always measures integration error, not user edits.
"""

from __future__ import annotations

import datetime as _dt
import json
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from ..core.forces import accelerations_and_potential
from ..diagnostics import (
    ELEMENT_NAMES,
    angular_momentum,
    bound_mask,
    kinetic_energy,
    lagrangian_radii,
    min_separation,
    osculating_elements,
    potential_energy,
    virial_ratio,
)

if TYPE_CHECKING:
    from ..core.simulation import Simulation

# name -> (dims, units, long_name)
SCHEMA: dict[str, tuple[tuple[str, ...], str, str]] = {
    "pos": (("time", "body", "axis"), "m", "position"),
    "vel": (("time", "body", "axis"), "m s-1", "velocity"),
    "acc": (("time", "body", "axis"), "m s-2", "gravitational acceleration"),
    "mass": (("time", "body"), "kg", "mass"),
    "alive": (("time", "body"), "1", "body takes part in the simulation"),
    "bound": (("time", "body"), "1", "negative energy relative to centre of mass"),
    "kinetic_energy": (("time", "body"), "J", "kinetic energy (inertial frame)"),
    "potential_energy": (("time", "body"), "J", "share of potential energy, ½mφ"),
    "angular_momentum": (("time", "body", "axis"), "kg m2 s-1", "angular momentum about COM"),
    "a": (("time", "body"), "m", "semi-major axis"),
    "e": (("time", "body"), "1", "eccentricity"),
    "inc": (("time", "body"), "rad", "inclination"),
    "raan": (("time", "body"), "rad", "longitude of ascending node"),
    "argp": (("time", "body"), "rad", "argument of periapsis"),
    "nu": (("time", "body"), "rad", "true anomaly"),
    "period": (("time", "body"), "s", "orbital period"),
    "specific_energy": (("time", "body"), "J kg-1", "two-body specific orbital energy"),
    "E_kin": (("time",), "J", "total kinetic energy"),
    "E_pot": (("time",), "J", "total potential energy"),
    "E_tot": (("time",), "J", "total energy"),
    "dE_rel": (("time",), "1", "relative energy drift since epoch start"),
    "P_tot": (("time", "axis"), "kg m s-1", "total linear momentum"),
    "L_tot": (("time", "axis"), "kg m2 s-1", "total angular momentum about COM"),
    "dL_rel": (("time",), "1", "|L - L0| / Σ|Lᵢ| since epoch start"),
    "com_pos": (("time", "axis"), "m", "centre of mass position"),
    "com_vel": (("time", "axis"), "m s-1", "centre of mass velocity"),
    "virial_ratio": (("time",), "1", "2K/|U| in the COM frame"),
    "min_separation": (("time",), "m", "smallest pairwise separation"),
    "lagrangian_radius": (("time", "fraction"), "m", "radius enclosing mass fraction"),
    "n_alive": (("time",), "1", "number of active bodies"),
    "n_bound": (("time",), "1", "number of bound bodies"),
    "G": (("time",), "m3 kg-1 s-2", "gravitational constant"),
    "softening": (("time",), "m", "softening length"),
    "dt": (("time",), "s", "time step"),
    "energy_epoch": (("time",), "1", "increments when energy is changed externally"),
    "wall_time_per_step": (("time",), "s", "mean wall-clock time per step since last sample"),
}


class Recorder:
    """Collects diagnostics every ``every`` steps.

    Args:
        every: Sampling interval in steps.
        primary: Body name used as the central body for osculating elements.
        fractions: Mass fractions for Lagrangian radii.
        store_acc: Record accelerations (costs nothing extra, but grows the output).
    """

    def __init__(
        self,
        every: int = 1,
        primary: str | None = None,
        fractions: Sequence[float] = (0.1, 0.5, 0.9),
        store_acc: bool = True,
    ):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.every = int(every)
        self.primary = primary
        self.fractions = tuple(float(f) for f in fractions)
        self.store_acc = store_acc
        self._buf: dict[str, list[Any]] = defaultdict(list)
        self._last_step: int | None = None
        self._epoch: int | None = None
        self._E0 = 0.0
        self._L0 = np.zeros(3)
        self._L_scale = 0.0
        self._last_wall = 0.0
        self._names: tuple[str, ...] | None = None

    def __len__(self) -> int:
        return len(self._buf["time"])

    def maybe_sample(self, sim: Simulation) -> bool:
        if sim.step_count % self.every == 0 and sim.step_count != self._last_step:
            self.sample(sim)
            return True
        return False

    def sample(self, sim: Simulation) -> None:
        s, p = sim.state, sim.params
        if self._names is None:
            self._names = s.names
            if self.primary is not None:
                s.index(self.primary)  # fail early on a bad primary name
        elif s.names != self._names:
            raise ValueError("The set of bodies changed during recording")

        m = s.active_mass
        acc, phi = accelerations_and_potential(s.pos, s.mass, p.G, p.softening, s.alive)
        com, com_v = s.com_pos(), s.com_vel()
        ke = kinetic_energy(m, s.vel)
        pe = potential_energy(m, phi)
        E = float(ke.sum() + pe.sum())
        L = angular_momentum(m, s.pos, s.vel, com, com_v)
        L_tot = L.sum(axis=0)
        if self._epoch != sim.energy_epoch:
            self._epoch, self._E0, self._L0 = sim.energy_epoch, E, L_tot
            # Normalize by Σ|Lᵢ| rather than |ΣLᵢ|, which can be ~0 (e.g. figure-eight).
            self._L_scale = float(np.linalg.norm(L, axis=1).sum())

        steps = sim.step_count - (self._last_step if self._last_step is not None else 0)
        wall = (sim.wall_time - self._last_wall) / steps if steps > 0 else np.nan
        self._last_wall, self._last_step = sim.wall_time, sim.step_count

        bound = bound_mask(s.vel, phi, com_v, s.alive)
        alive_idx = s.alive
        b = self._buf
        b["time"].append(s.t)
        b["step"].append(sim.step_count)
        b["pos"].append(s.pos.copy())
        b["vel"].append(s.vel.copy())
        if self.store_acc:
            b["acc"].append(acc)
        b["mass"].append(s.mass.copy())
        b["alive"].append(s.alive.copy())
        b["bound"].append(bound)
        b["kinetic_energy"].append(ke)
        b["potential_energy"].append(pe)
        b["angular_momentum"].append(L)
        b["E_kin"].append(float(ke.sum()))
        b["E_pot"].append(float(pe.sum()))
        b["E_tot"].append(E)
        b["dE_rel"].append((E - self._E0) / abs(self._E0) if self._E0 else np.nan)
        b["P_tot"].append((m[:, None] * s.vel).sum(axis=0))
        b["L_tot"].append(L_tot)
        b["dL_rel"].append(
            float(np.linalg.norm(L_tot - self._L0)) / self._L_scale if self._L_scale > 0 else np.nan
        )
        b["com_pos"].append(com)
        b["com_vel"].append(com_v)
        b["virial_ratio"].append(
            virial_ratio(float(kinetic_energy(m, s.vel, com_v).sum()), float(pe.sum()))
        )
        b["min_separation"].append(min_separation(s.pos, s.alive)[0])
        b["lagrangian_radius"].append(
            lagrangian_radii(s.pos[alive_idx], s.mass[alive_idx], com, self.fractions)
        )
        b["n_alive"].append(int(s.alive.sum()))
        b["n_bound"].append(int(bound.sum()))
        b["G"].append(p.G)
        b["softening"].append(p.softening)
        b["dt"].append(p.dt)
        b["energy_epoch"].append(sim.energy_epoch)
        b["wall_time_per_step"].append(wall)

        if self.primary is not None:
            k = s.index(self.primary)
            elements = osculating_elements(s.pos, s.vel, s.mass, p.G, k)
            for name in ELEMENT_NAMES:
                values = elements[name]
                values[~s.alive] = np.nan
                if not s.alive[k]:
                    values[:] = np.nan
                b[name].append(values)

    def to_dataset(self, sim: Simulation | None = None) -> xr.Dataset:
        """Build the Dataset. Pass ``sim`` to embed its parameters and metadata as attrs."""
        if not len(self):
            raise ValueError("Nothing recorded yet")
        data_vars = {}
        for name, (dims, units, long_name) in SCHEMA.items():
            if name not in self._buf:
                continue
            data_vars[name] = xr.Variable(
                dims, np.asarray(self._buf[name]), {"units": units, "long_name": long_name}
            )
        coords = {
            "time": ("time", np.asarray(self._buf["time"]), {"units": "s"}),
            "step": ("time", np.asarray(self._buf["step"], dtype=np.int64)),
            "body": list(self._names or ()),
            "axis": ["x", "y", "z"],
            "fraction": list(self.fractions),
        }
        from .. import __version__

        attrs: dict[str, Any] = {
            "title": "gravity-engine run",
            "units_system": "SI",
            "engine_version": __version__,
            "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
            "sample_every": self.every,
            "primary": self.primary or "",
        }
        if sim is not None:
            attrs["params_json"] = json.dumps(sim.params.to_dict())
            attrs["integrator"] = sim.params.integrator
            attrs["final_step"] = sim.step_count
            attrs["metadata_json"] = json.dumps(sim.metadata, default=str)
        return xr.Dataset(data_vars, coords, attrs)

"""System state stored as contiguous numpy arrays."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _vec3(value: ArrayLike, what: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (3,):
        raise ValueError(f"{what} must have 3 components, got shape {arr.shape}")
    return arr.copy()


@dataclass
class Body:
    """A single body description, used to build a :class:`State`."""

    name: str
    mass: float
    pos: ArrayLike = (0.0, 0.0, 0.0)
    vel: ArrayLike = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        self.mass = float(self.mass)
        if not np.isfinite(self.mass) or self.mass < 0:
            raise ValueError(f"Body {self.name!r}: mass must be finite and >= 0, got {self.mass}")
        self.pos = _vec3(self.pos, f"Body {self.name!r} position")
        self.vel = _vec3(self.vel, f"Body {self.name!r} velocity")


@dataclass
class State:
    """Positions, velocities and masses of ``N`` bodies at time ``t``.

    Arrays have shapes ``pos``/``vel``: ``(N, 3)``, ``mass``/``alive``: ``(N,)``.
    Bodies flagged ``alive=False`` (removed, escaped) are kept in place so the
    body axis of recorded data stays stable, but exert no force and do not move.
    """

    pos: FloatArray
    vel: FloatArray
    mass: FloatArray
    names: tuple[str, ...]
    alive: BoolArray = field(default=None)  # type: ignore[assignment]
    t: float = 0.0

    def __post_init__(self) -> None:
        self.pos = np.array(self.pos, dtype=np.float64)
        self.vel = np.array(self.vel, dtype=np.float64)
        self.mass = np.array(self.mass, dtype=np.float64).reshape(-1)
        self.names = tuple(str(n) for n in self.names)
        n = len(self.names)
        if self.alive is None:
            self.alive = np.ones(n, dtype=bool)
        else:
            self.alive = np.array(self.alive, dtype=bool).reshape(-1)
        if self.pos.shape != (n, 3) or self.vel.shape != (n, 3):
            raise ValueError(f"pos/vel must have shape ({n}, 3)")
        if self.mass.shape != (n,) or self.alive.shape != (n,):
            raise ValueError(f"mass/alive must have shape ({n},)")
        if len(set(self.names)) != n:
            dupes = sorted({x for x in self.names if self.names.count(x) > 1})
            raise ValueError(f"Body names must be unique, duplicates: {dupes}")
        if np.any(self.mass < 0) or not np.all(np.isfinite(self.mass)):
            raise ValueError("Masses must be finite and >= 0")

    @classmethod
    def from_bodies(cls, bodies: Sequence[Body], t: float = 0.0) -> State:
        if not bodies:
            raise ValueError("At least one body is required")
        return cls(
            pos=np.stack([b.pos for b in bodies]),
            vel=np.stack([b.vel for b in bodies]),
            mass=np.array([b.mass for b in bodies]),
            names=tuple(b.name for b in bodies),
            t=t,
        )

    @property
    def n(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"No body named {name!r}") from None

    def copy(self) -> State:
        return State(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            mass=self.mass.copy(),
            names=self.names,
            alive=self.alive.copy(),
            t=self.t,
        )

    @property
    def active_mass(self) -> FloatArray:
        return np.where(self.alive, self.mass, 0.0)

    @property
    def total_mass(self) -> float:
        return float(self.active_mass.sum())

    def com_pos(self) -> FloatArray:
        m = self.active_mass
        total = m.sum()
        return (m @ self.pos) / total if total > 0 else np.zeros(3)

    def com_vel(self) -> FloatArray:
        m = self.active_mass
        total = m.sum()
        return (m @ self.vel) / total if total > 0 else np.zeros(3)

    def to_com_frame(self) -> None:
        """Shift positions and velocities so the centre of mass is at rest at the origin."""
        self.pos -= self.com_pos()
        self.vel -= self.com_vel()

    def bodies(self) -> list[Body]:
        return [
            Body(name, float(m), p, v)
            for name, m, p, v in zip(self.names, self.mass, self.pos, self.vel, strict=True)
        ]

"""Time integrators.

Every integrator advances ``(pos, vel)`` by ``dt`` given an acceleration
function ``accel(pos) -> acc`` and returns new arrays (inputs are not mutated).

=============  =====  ==========  ===================
name           order  symplectic  force evals / step
=============  =====  ==========  ===================
``euler``      1      yes         1
``leapfrog``   2      yes         1 (cached)
``yoshida4``   4      yes         3
``rk4``        4      no          4
=============  =====  ==========  ===================

Symplectic schemes keep energy error bounded over long runs; RK4 is more
accurate per step but drifts secularly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

from .state import FloatArray

AccelFn = Callable[[FloatArray], FloatArray]


class Integrator(ABC):
    name: ClassVar[str]
    order: ClassVar[int]
    symplectic: ClassVar[bool]

    def reset(self) -> None:  # noqa: B027 - optional hook
        """Drop any cached data (call whenever forces or state change externally)."""

    @abstractmethod
    def step(
        self, pos: FloatArray, vel: FloatArray, dt: float, accel: AccelFn
    ) -> tuple[FloatArray, FloatArray]: ...


class SymplecticEuler(Integrator):
    """Kick then drift. First order; the scheme used by the legacy engine."""

    name = "euler"
    order = 1
    symplectic = True

    def step(self, pos, vel, dt, accel):
        vel1 = vel + dt * accel(pos)
        return pos + dt * vel1, vel1


class Leapfrog(Integrator):
    """Kick-drift-kick leapfrog (velocity Verlet).

    The acceleration at the end of a step is reused at the start of the next,
    so it costs one force evaluation per step.
    """

    name = "leapfrog"
    order = 2
    symplectic = True

    def __init__(self) -> None:
        self._cached_pos: FloatArray | None = None
        self._cached_acc: FloatArray | None = None

    def reset(self) -> None:
        self._cached_pos = None
        self._cached_acc = None

    def step(self, pos, vel, dt, accel):
        if self._cached_pos is pos and self._cached_acc is not None:
            a0 = self._cached_acc
        else:
            a0 = accel(pos)
        v_half = vel + 0.5 * dt * a0
        pos1 = pos + dt * v_half
        a1 = accel(pos1)
        vel1 = v_half + 0.5 * dt * a1
        self._cached_pos, self._cached_acc = pos1, a1
        return pos1, vel1


_CBRT2 = 2.0 ** (1.0 / 3.0)
_W1 = 1.0 / (2.0 - _CBRT2)
_W0 = -_CBRT2 / (2.0 - _CBRT2)


class Yoshida4(Integrator):
    """Fourth-order symplectic integrator (Yoshida 1990), three leapfrog sub-steps."""

    name = "yoshida4"
    order = 4
    symplectic = True

    C = (_W1 / 2, (_W0 + _W1) / 2, (_W0 + _W1) / 2, _W1 / 2)
    D = (_W1, _W0, _W1)

    def step(self, pos, vel, dt, accel):
        x = pos + self.C[0] * dt * vel
        v = vel + self.D[0] * dt * accel(x)
        x = x + self.C[1] * dt * v
        v = v + self.D[1] * dt * accel(x)
        x = x + self.C[2] * dt * v
        v = v + self.D[2] * dt * accel(x)
        x = x + self.C[3] * dt * v
        return x, v


class RK4(Integrator):
    """Classical fourth-order Runge-Kutta on the first-order system (x, v)."""

    name = "rk4"
    order = 4
    symplectic = False

    def step(self, pos, vel, dt, accel):
        k1x, k1v = vel, accel(pos)
        k2x, k2v = vel + 0.5 * dt * k1v, accel(pos + 0.5 * dt * k1x)
        k3x, k3v = vel + 0.5 * dt * k2v, accel(pos + 0.5 * dt * k2x)
        k4x, k4v = vel + dt * k3v, accel(pos + dt * k3x)
        pos1 = pos + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        vel1 = vel + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        return pos1, vel1


INTEGRATORS: dict[str, type[Integrator]] = {
    cls.name: cls for cls in (SymplecticEuler, Leapfrog, Yoshida4, RK4)
}
_ALIASES = {"verlet": "leapfrog", "kdk": "leapfrog", "velocity_verlet": "leapfrog"}


def get_integrator(name: str) -> Integrator:
    key = _ALIASES.get(name.lower(), name.lower())
    try:
        return INTEGRATORS[key]()
    except KeyError:
        raise ValueError(
            f"Unknown integrator {name!r}. Available: {', '.join(INTEGRATORS)}"
        ) from None


__all__ = [
    "INTEGRATORS",
    "RK4",
    "AccelFn",
    "Integrator",
    "Leapfrog",
    "SymplecticEuler",
    "Yoshida4",
    "get_integrator",
]

"""Physical constants and unit parsing.

The engine works in SI internally. Configuration files may use quantities such
as ``"1.5 AU"`` or ``"10 yr"``; :func:`parse_quantity` converts them to SI.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

G_SI = 6.6743e-11  # m^3 kg^-1 s^-2

# Lengths
KM = 1e3
AU = 1.495978707e11
LY = 9.4607304725808e15
PC = 3.0856775814913673e16

# Times
MINUTE = 60.0
HOUR = 3600.0
DAY = 86400.0
YEAR = 365.25 * DAY  # Julian year

# Masses
M_SUN = 1.98847e30
M_EARTH = 5.9722e24
M_JUPITER = 1.89813e27

UNITS: dict[str, float] = {
    # dimensionless / SI base
    "": 1.0,
    "m": 1.0,
    "s": 1.0,
    "kg": 1.0,
    "rad": 1.0,
    # lengths
    "km": KM,
    "au": AU,
    "ly": LY,
    "pc": PC,
    # times
    "min": MINUTE,
    "h": HOUR,
    "d": DAY,
    "day": DAY,
    "days": DAY,
    "yr": YEAR,
    "year": YEAR,
    "years": YEAR,
    # masses
    "msun": M_SUN,
    "mearth": M_EARTH,
    "mjup": M_JUPITER,
    # velocities
    "m/s": 1.0,
    "km/s": KM,
    "au/yr": AU / YEAR,
    "au/d": AU / DAY,
    # angles
    "deg": math.pi / 180.0,
}


def parse_quantity(value: float | int | str) -> float:
    """Convert ``value`` to an SI float.

    Numbers are returned unchanged. Strings are ``"<number> [unit]"`` where the
    unit is one of :data:`UNITS` (case-insensitive), e.g. ``"1 AU"``,
    ``"365.25 d"``, ``"30 km/s"``, ``"7.5 deg"``.
    """
    if isinstance(value, bool):
        raise TypeError(f"Expected a number or quantity string, got bool {value!r}")
    if isinstance(value, int | float):
        return float(value)
    if not isinstance(value, str):
        raise TypeError(f"Expected a number or quantity string, got {type(value).__name__}")

    parts = value.strip().split(maxsplit=1)
    if not parts:
        raise ValueError("Empty quantity string")
    try:
        number = float(parts[0])
    except ValueError as exc:
        raise ValueError(f"Cannot parse number in quantity {value!r}") from exc
    unit = parts[1].strip().lower().replace(" ", "") if len(parts) > 1 else ""
    if unit not in UNITS:
        known = ", ".join(sorted(u for u in UNITS if u))
        raise ValueError(f"Unknown unit {unit!r} in {value!r}. Known units: {known}")
    return number * UNITS[unit]


def parse_vector(values: Iterable[float | int | str]) -> list[float]:
    """Parse a 3-vector whose components may each carry a unit."""
    out = [parse_quantity(v) for v in values]
    if len(out) != 3:
        raise ValueError(f"Expected 3 components, got {len(out)}")
    return out

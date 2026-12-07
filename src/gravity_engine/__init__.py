"""gravity-engine: vectorized N-body gravity with structured, graphable run data."""

__version__ = "0.2.0"

from .core import Body, Event, SimParams, Simulation, State
from .io import Recorder, Run, load_run, save_run
from .scenarios import PRESETS, get_preset, load_config, run_config

__all__ = [
    "PRESETS",
    "Body",
    "Event",
    "Recorder",
    "Run",
    "SimParams",
    "Simulation",
    "State",
    "__version__",
    "get_preset",
    "load_config",
    "load_run",
    "run_config",
    "save_run",
]

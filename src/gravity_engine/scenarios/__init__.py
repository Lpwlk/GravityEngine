"""Initial conditions: presets and TOML run configurations."""

from .config import RunConfig, apply_overrides, config_from_dict, load_config, run_config
from .presets import PRESETS, Scenario, get_preset

__all__ = [
    "PRESETS",
    "RunConfig",
    "Scenario",
    "apply_overrides",
    "config_from_dict",
    "get_preset",
    "load_config",
    "run_config",
]

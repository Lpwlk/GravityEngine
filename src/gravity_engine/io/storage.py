"""Persist runs to disk and expose them as tidy tables.

A run directory contains::

    dataset.zarr/     full labelled Dataset (xarray + zarr)
    bodies.parquet    long table, one row per (time, body)
    system.parquet    one row per sample time
    events.parquet    event log
    manifest.json     summary + file list

The Parquet files are derived from the Dataset for convenience (pandas, polars,
DuckDB, spreadsheets...); the Zarr store is the source of truth.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import xarray as xr

from ..core.simulation import Event

DATASET = "dataset.zarr"
BODIES = "bodies.parquet"
SYSTEM = "system.parquet"
EVENTS = "events.parquet"
MANIFEST = "manifest.json"


def events_frame(events: Sequence[Event]) -> pd.DataFrame:
    """Event log as a DataFrame (``detail`` serialized to JSON)."""
    return pd.DataFrame(
        {
            "step": pd.Series([e.step for e in events], dtype="int64"),
            "time": pd.Series([e.t for e in events], dtype="float64"),
            "kind": pd.Series([e.kind for e in events], dtype="string"),
            "bodies": pd.Series([", ".join(e.bodies) for e in events], dtype="string"),
            "detail": pd.Series([json.dumps(e.detail) for e in events], dtype="string"),
        }
    )


def _flatten(ds: xr.Dataset, index_dims: tuple[str, ...]) -> pd.DataFrame:
    """Columns for every variable with dims ``index_dims`` (+ optionally axis/fraction).

    Vector components become ``<name>_x``/``_y``/``_z``; Lagrangian radii become
    ``lagrangian_radius_10`` etc. Column order follows the Dataset.
    """
    columns: dict[str, xr.DataArray] = {}
    for name, da in ds.data_vars.items():
        if da.dims[: len(index_dims)] != index_dims:
            continue
        extra = da.dims[len(index_dims) :]
        if not extra:
            columns[str(name)] = da
        elif len(extra) == 1 and extra[0] in {"axis", "fraction"}:
            for label in da[extra[0]].values:
                suffix = f"{round(label * 100):02d}" if extra[0] == "fraction" else str(label)
                columns[f"{name}_{suffix}"] = da.sel({extra[0]: label}, drop=True)
    frame = xr.Dataset(columns).reset_coords(drop=True).to_dataframe(dim_order=list(index_dims))
    return frame[list(columns)]


def bodies_frame(ds: xr.Dataset) -> pd.DataFrame:
    """Long table indexed by ``(time, body)``: positions, energies, elements..."""
    frame = _flatten(ds, ("time", "body"))
    steps = ds["step"].to_series()
    frame.insert(0, "step", steps.loc[frame.index.get_level_values("time")].to_numpy())
    return frame


def system_frame(ds: xr.Dataset) -> pd.DataFrame:
    """Table indexed by ``time``: energies, drifts, momenta, Lagrangian radii..."""
    frame = _flatten(ds, ("time",))
    frame.insert(0, "step", ds["step"].values)
    return frame


@dataclass
class Run:
    dataset: xr.Dataset
    events: pd.DataFrame
    path: Path | None = None

    def bodies(self) -> pd.DataFrame:
        return bodies_frame(self.dataset)

    def system(self) -> pd.DataFrame:
        return system_frame(self.dataset)


def save_run(
    path: str | Path,
    dataset: xr.Dataset,
    events: Sequence[Event] | pd.DataFrame = (),
    *,
    overwrite: bool = False,
    extra_files: dict[str, str] | None = None,
) -> Path:
    """Write a run directory. ``extra_files`` maps file names to text contents (e.g. config)."""
    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists (pass overwrite=True to replace it)")
        if not (path / MANIFEST).exists():
            raise FileExistsError(f"Refusing to overwrite {path}: not a gravity-engine run")
        shutil.rmtree(path)
    path.mkdir(parents=True)

    ev = events if isinstance(events, pd.DataFrame) else events_frame(events)
    dataset.to_zarr(path / DATASET, mode="w", zarr_format=2, consolidated=True)
    bodies_frame(dataset).to_parquet(path / BODIES)
    system_frame(dataset).to_parquet(path / SYSTEM)
    ev.to_parquet(path / EVENTS, index=False)
    for name, text in (extra_files or {}).items():
        (path / name).write_text(text)

    manifest = {
        "format": "gravity-engine-run",
        "format_version": 1,
        "engine_version": dataset.attrs.get("engine_version"),
        "n_samples": int(dataset.sizes["time"]),
        "n_bodies": int(dataset.sizes["body"]),
        "bodies": [str(b) for b in dataset["body"].values],
        "t_start": float(dataset["time"].values[0]),
        "t_end": float(dataset["time"].values[-1]),
        "n_events": len(ev),
        "files": sorted([DATASET, BODIES, SYSTEM, EVENTS, *(extra_files or {})]),
    }
    (path / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return path


def load_run(path: str | Path) -> Run:
    """Load a run directory written by :func:`save_run` (data is read into memory)."""
    path = Path(path)
    if not (path / MANIFEST).exists():
        raise FileNotFoundError(f"{path} is not a gravity-engine run (no {MANIFEST})")
    with xr.open_zarr(path / DATASET, consolidated=True) as ds:
        dataset = ds.load()
    events = pd.read_parquet(path / EVENTS)
    return Run(dataset, events, path)

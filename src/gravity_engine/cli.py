"""Command-line interface: ``gravity run | presets | info | plot``."""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.progress import TimeRemainingColumn as Remaining
from rich.table import Table

from . import __version__
from .io import load_run, save_run
from .scenarios import PRESETS, config_from_dict, load_config

console = Console()


def _parse_set(items: list[str]) -> dict[str, Any]:
    """``key=value`` pairs; values are parsed as TOML literals, else kept as strings."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        out[key.strip()] = value
    return out


def _fmt_time(seconds: float) -> str:
    for unit, size in (("yr", 365.25 * 86400), ("d", 86400), ("h", 3600)):
        if abs(seconds) >= size:
            return f"{seconds / size:.4g} {unit}"
    return f"{seconds:.4g} s"


def _max_abs(values: np.ndarray) -> str:
    finite = np.abs(values[np.isfinite(values)])
    return f"{finite.max():.3e}" if finite.size else "n/a"


def cmd_presets(_: argparse.Namespace) -> int:
    table = Table(title="Presets")
    table.add_column("name", style="bold cyan")
    table.add_column("description")
    table.add_column("options", style="dim")
    for name, factory in PRESETS.items():
        params = ", ".join(
            f"{p.name}={p.default!r}" for p in inspect.signature(factory).parameters.values()
        )
        doc = (factory.__doc__ or "").strip().splitlines()[0]
        table.add_row(name, doc, params)
    console.print(table)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    overrides = _parse_set(args.set or [])
    if args.config:
        cfg = load_config(args.config, overrides)
    elif args.preset:
        cfg = config_from_dict(
            {"name": args.preset, "scenario": {"preset": args.preset}}, overrides
        )
    else:
        raise SystemExit("Give a config file or --preset NAME")

    out = (
        Path(args.output)
        if args.output
        else Path("runs") / (f"{cfg.name}-{dt.datetime.now():%Y%m%d-%H%M%S}")
    )
    sim, recorder = cfg.build()
    p = sim.params
    console.print(
        f"[bold]{cfg.name}[/]: {sim.state.n} bodies, {cfg.steps} steps of {_fmt_time(p.dt)} "
        f"({_fmt_time(cfg.steps * p.dt)}), integrator [cyan]{p.integrator}[/], "
        f"sampling every {cfg.sample_every} steps"
    )
    t0 = time.perf_counter()
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        Remaining(),
        console=console,
        disable=args.quiet,
    ) as progress:
        task = progress.add_task("integrating", total=cfg.steps)
        sim.run(cfg.steps, recorder, lambda n: progress.advance(task, n))
    elapsed = time.perf_counter() - t0

    ds = recorder.to_dataset(sim)
    save_run(
        out,
        ds,
        sim.events,
        overwrite=args.overwrite,
        extra_files={"config.json": json.dumps(cfg.source, indent=2, default=str)},
    )

    kinds: dict[str, int] = {}
    for e in sim.events:
        kinds[e.kind] = kinds.get(e.kind, 0) + 1
    summary = Table(show_header=False, box=None)
    summary.add_row("wall time", f"{elapsed:.2f} s ({cfg.steps / elapsed:,.0f} steps/s)")
    summary.add_row("samples", str(ds.sizes["time"]))
    summary.add_row("max |ΔE/E|", _max_abs(ds["dE_rel"].values))
    summary.add_row("max |ΔL/L|", _max_abs(ds["dL_rel"].values))
    summary.add_row("bodies alive / bound", f"{int(ds['n_alive'][-1])} / {int(ds['n_bound'][-1])}")
    summary.add_row("events", ", ".join(f"{k}: {v}" for k, v in kinds.items()) or "none")
    summary.add_row("saved to", f"[green]{out}[/]")
    console.print(summary)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    run = load_run(args.run)
    ds = run.dataset
    console.print(
        f"[bold]{args.run}[/]  engine {ds.attrs.get('engine_version')}, "
        f"integrator {ds.attrs.get('integrator')}, primary {ds.attrs.get('primary') or '-'}"
    )
    console.print(
        f"{ds.sizes['time']} samples from {_fmt_time(float(ds.time[0]))} "
        f"to {_fmt_time(float(ds.time[-1]))}, {ds.sizes['body']} bodies"
    )
    table = Table(title="Bodies at end of run")
    for col in ("body", "mass [kg]", "alive", "bound", "|r - com| [m]", "|v| [m/s]", "a [m]", "e"):
        table.add_column(col)
    last = ds.isel(time=-1)
    r = np.linalg.norm((last.pos - last.com_pos).values, axis=1)
    v = np.linalg.norm(last.vel.values, axis=1)
    for k, name in enumerate(ds.body.values):
        a = float(last["a"][k]) if "a" in ds else np.nan
        e = float(last["e"][k]) if "e" in ds else np.nan
        table.add_row(
            str(name),
            f"{float(last.mass[k]):.3e}",
            str(bool(last.alive[k])),
            str(bool(last.bound[k])),
            f"{r[k]:.3e}",
            f"{v[k]:.3e}",
            f"{a:.4e}",
            f"{e:.4f}",
        )
    console.print(table)
    console.print(f"max |ΔE/E| = {_max_abs(ds['dE_rel'].values)}")
    if len(run.events):
        console.print(run.events.to_string(max_rows=args.max_events))
    else:
        console.print("no events")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    try:
        from .views import trajectories_3d
    except ImportError:
        raise SystemExit("Plotting needs plotly: pip install 'gravity-engine[viz]'") from None
    run = load_run(args.run)
    fig = trajectories_3d(run.dataset, frame=args.frame, max_frames=args.frames, trail=args.trail)
    out = Path(args.output) if args.output else Path(args.run) / "trajectories.html"
    fig.write_html(out, include_plotlyjs="cdn")
    console.print(f"wrote [green]{out}[/]")
    if args.show:
        fig.show()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gravity", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run a TOML config or a preset and save the results")
    p.add_argument("config", nargs="?", help="TOML configuration file")
    p.add_argument("--preset", help="run a preset with its defaults instead of a config")
    p.add_argument(
        "-s",
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help='override a config value, e.g. simulation.dt="2 d" (repeatable)',
    )
    p.add_argument("-o", "--output", help="run directory (default: runs/<name>-<timestamp>)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    p.add_argument("-q", "--quiet", action="store_true", help="hide the progress bar")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("presets", help="list available presets")
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("info", help="summarize a saved run")
    p.add_argument("run")
    p.add_argument("--max-events", type=int, default=30)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("plot", help="animated 3D trajectories of a saved run (HTML)")
    p.add_argument("run")
    p.add_argument("--frame", default="com", help="inertial, com, or a body name")
    p.add_argument("--frames", type=int, default=300, help="max animation frames")
    p.add_argument("--trail", type=int, default=50, help="trail length in frames")
    p.add_argument("-o", "--output", help="HTML file (default: <run>/trajectories.html)")
    p.add_argument("--show", action="store_true", help="open in the browser")
    p.set_defaults(func=cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, FileExistsError, FileNotFoundError) as exc:
        console.print(f"[red]error:[/] {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

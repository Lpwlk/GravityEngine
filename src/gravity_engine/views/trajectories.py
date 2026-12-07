"""Animated 3D trajectories from a recorded Dataset (requires the ``viz`` extra)."""

from __future__ import annotations

import numpy as np
import xarray as xr

from ..units import DAY


def reframe(ds: xr.Dataset, frame: str = "inertial") -> xr.DataArray:
    """Positions in another reference frame: ``inertial``, ``com`` or a body name."""
    if frame == "inertial":
        return ds["pos"]
    if frame == "com":
        return ds["pos"] - ds["com_pos"]
    if frame in ds["body"].values:
        return ds["pos"] - ds["pos"].sel(body=frame)
    raise ValueError(f"Unknown frame {frame!r}: use 'inertial', 'com' or a body name")


def trajectories_3d(
    ds: xr.Dataset,
    frame: str = "com",
    max_frames: int = 300,
    trail: int = 50,
    fps: int = 30,
    time_unit: float = DAY,
):
    """Plotly figure: full orbits faintly, plus an animated head and trail per body."""
    import plotly.graph_objects as go

    pos = reframe(ds, frame).transpose("time", "body", "axis").values
    names = [str(b) for b in ds["body"].values]
    alive = ds["alive"].values
    pos = np.where(alive[..., None], pos, np.nan)
    t = ds["time"].values / time_unit
    n_t = len(t)
    idx = np.unique(np.linspace(0, n_t - 1, min(max_frames, n_t)).astype(int))
    colors = [f"hsl({int(360 * k / max(len(names), 1))},70%,60%)" for k in range(len(names))]

    def heads(i: int) -> list:
        lo = max(0, i - trail * max(1, n_t // len(idx)))
        out = []
        for k, name in enumerate(names):
            seg = pos[lo : i + 1, k]
            out.append(
                go.Scatter3d(
                    x=seg[:, 0],
                    y=seg[:, 1],
                    z=seg[:, 2],
                    mode="lines",
                    line={"color": colors[k], "width": 4},
                    name=name,
                    legendgroup=name,
                    showlegend=False,
                )
            )
            out.append(
                go.Scatter3d(
                    x=[pos[i, k, 0]],
                    y=[pos[i, k, 1]],
                    z=[pos[i, k, 2]],
                    mode="markers",
                    marker={"color": colors[k], "size": 4},
                    name=name,
                    legendgroup=name,
                    showlegend=False,
                )
            )
        return out

    orbits = [
        go.Scatter3d(
            x=pos[:, k, 0],
            y=pos[:, k, 1],
            z=pos[:, k, 2],
            mode="lines",
            name=name,
            legendgroup=name,
            line={"color": colors[k], "width": 1},
            opacity=0.25,
        )
        for k, name in enumerate(names)
    ]
    n_static = len(orbits)
    dynamic_ids = list(range(n_static, n_static + 2 * len(names)))
    unit = "d" if time_unit == DAY else "units"
    frames = [
        go.Frame(
            data=heads(i),
            traces=dynamic_ids,
            name=str(i),
            layout={"title": {"text": f"t = {t[i]:.1f} {unit}"}},
        )
        for i in idx
    ]
    play = {
        "frame": {"duration": 1000 // fps, "redraw": True},
        "fromcurrent": True,
        "transition": {"duration": 0},
    }
    fig = go.Figure(
        data=orbits + heads(int(idx[0])),
        frames=frames,
        layout=go.Layout(
            template="plotly_dark",
            title={"text": f"t = {t[0]:.1f} {unit} — frame: {frame}"},
            scene={"aspectmode": "data"},
            margin={"t": 40, "b": 0, "l": 0, "r": 0},
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "left",
                    "x": 0,
                    "y": 0,
                    "buttons": [
                        {"label": "Play", "method": "animate", "args": [None, play]},
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}],
                        },
                    ],
                }
            ],
            sliders=[
                {
                    "x": 0.1,
                    "len": 0.9,
                    "y": 0,
                    "steps": [
                        {
                            "label": f"{t[i]:.0f}",
                            "method": "animate",
                            "args": [
                                [str(i)],
                                {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"},
                            ],
                        }
                        for i in idx
                    ],
                }
            ],
        ),
    )
    return fig

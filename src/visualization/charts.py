"""Plotly figures and tables for the dashboard, built from the pipeline outputs
(tracks.csv, ball.csv, summary.json) and the training metrics JSON files."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import config
from src.visualization.analytics import BALL_SOURCES, per_frame_counts, track_durations

C = config.CHART_COLORS
_LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
               legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))


def counts_over_time(tracks: pd.DataFrame, n_frames: int, fps: float) -> go.Figure:
    counts = per_frame_counts(tracks, n_frames).reset_index()
    counts["time_s"] = counts["frame"] / fps
    fig = go.Figure()
    for cls in ("player", "referee"):
        fig.add_scatter(x=counts["time_s"], y=counts[cls], name=f"{cls}s", mode="lines",
                        line=dict(width=2, color=C[cls]), hovertemplate="%{y}")
    fig.update_layout(title="People tracked per frame", xaxis_title="time (s)", yaxis_title="tracks in frame",
                      **_LAYOUT)
    return fig


def team_distribution(summary: dict) -> go.Figure:
    share = summary["teams"]["player_frame_share"]
    ids = summary["teams"]["player_track_ids"]
    teams = [t for t in ("A", "B", "unknown") if t in share]
    fig = go.Figure(go.Bar(
        x=[f"team {t}" if t != "unknown" else t for t in teams], y=[share[t] * 100 for t in teams],
        marker_color=[C[t] for t in teams], text=[f"{share[t]:.0%}" for t in teams], textposition="outside",
        customdata=[ids[t] for t in teams], hovertemplate="%{y:.1f}% of player frames<br>%{customdata} track IDs<extra></extra>"))
    fig.update_layout(title="Team split (share of player detections)", yaxis_title="% of player frames",
                      **{**_LAYOUT, "hovermode": "closest"})
    fig.update_yaxes(range=[0, 105])
    return fig


def track_duration_histogram(tracks: pd.DataFrame, fps: float) -> go.Figure:
    d = track_durations(tracks, fps)
    fig = px.histogram(d, x="seconds", color="class", nbins=30, barmode="stack",
                       color_discrete_map={"player": C["player"], "referee": C["referee"]})
    fig.update_traces(marker_line_color="white", marker_line_width=1)
    fig.update_layout(title="How long each track ID lasts", xaxis_title="seconds visible",
                      yaxis_title="track IDs", **{**_LAYOUT, "hovermode": "closest"})
    return fig


def ball_status(ball: pd.DataFrame, fps: float) -> go.Figure:
    """Ball source per frame as a strip over time."""
    b = ball.assign(time_s=ball["frame"] / fps)
    fig = go.Figure()
    for src in BALL_SOURCES:
        part = b[b["source"] == src]
        fig.add_scatter(x=part["time_s"], y=[src] * len(part), mode="markers", name=f"{src} ({len(part)})",
                        marker=dict(symbol="line-ns-open", size=14, color=C[src], line=dict(width=2)),
                        hovertemplate="%{x:.2f} s<extra>" + src + "</extra>")
    fig.update_layout(title="Ball status over time", xaxis_title="time (s)", height=260,
                      **{**_LAYOUT, "hovermode": "closest"})
    fig.update_yaxes(categoryorder="array", categoryarray=list(BALL_SOURCES)[::-1])
    return fig


def ball_trajectory(ball: pd.DataFrame, width: int, height: int, fps: float) -> go.Figure:
    """Ball path in image pixels (includes camera motion)."""
    b = ball.dropna(subset=["x", "y"]).assign(time_s=lambda d: d["frame"] / fps)
    fig = go.Figure()
    for src in ("detected", "estimated"):
        part = b[b["source"] == src]
        fig.add_scatter(x=part["x"], y=part["y"], mode="markers", name=src,
                        marker=dict(size=8 if src == "detected" else 7, color=C[src],
                                    symbol="circle" if src == "detected" else "circle-open",
                                    line=dict(width=1, color="white" if src == "detected" else C[src])),
                        customdata=part["time_s"], hovertemplate="%{customdata:.2f} s · (%{x:.0f}, %{y:.0f})")
    fig.update_layout(title="Ball positions in the image (pixels, include camera motion)",
                      xaxis_title="x (px)", yaxis_title="y (px)", **{**_LAYOUT, "hovermode": "closest"})
    fig.update_xaxes(range=[0, width])
    fig.update_yaxes(range=[height, 0], scaleanchor="x")  # image coordinates: y grows downwards
    return fig


def load_metrics(paths: dict[str, Path] | None = None) -> dict[str, dict]:
    """Training metrics per model target; targets whose file is missing are left out."""
    out = {}
    for target, path in (paths or config.METRICS_FILES).items():
        if Path(path).is_file():
            out[target] = json.loads(Path(path).read_text(encoding="utf-8"))
    return out


def metrics_table(metrics: dict[str, dict], split: str = "test") -> pd.DataFrame:
    rows = []
    for target, m in metrics.items():
        s = m.get(split)
        if not s:
            continue
        for cls, v in s["per_class"].items():
            rows.append({"model": target, "class": cls, "images": s.get("images"), **v})
    cols = ["model", "class", "images", "precision", "recall", "mAP50", "mAP50-95"]
    return pd.DataFrame(rows, columns=cols)

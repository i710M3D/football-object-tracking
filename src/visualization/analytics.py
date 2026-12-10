"""Analytics from tracks.csv and ball.csv.

Unique IDs are reported as "track IDs", not players: ID switches inflate them.
Ball positions are image pixels and include camera motion. No possession, speed
or distance is computed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import config

BALL_SOURCES = ("detected", "estimated", "lost")


def per_frame_counts(tracks: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    """Players and referees per frame, including frames with none."""
    counts = tracks.groupby(["frame", "class"]).size().unstack(fill_value=0) if len(tracks) else pd.DataFrame()
    counts = counts.reindex(index=range(n_frames), columns=["player", "referee"], fill_value=0)
    counts.index.name = "frame"
    return counts.fillna(0).astype(int)


def track_durations(tracks: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Frames each track ID was visible, with its class and final team."""
    if not len(tracks):
        return pd.DataFrame(columns=["track_id", "class", "team", "frames", "seconds"])
    g = tracks.groupby("track_id")
    out = pd.DataFrame({"class": g["class"].agg(lambda s: s.mode().iat[0]),
                        "team": g["team"].agg(lambda s: s.mode().iat[0]),
                        "frames": g.size()}).reset_index()
    out["seconds"] = out["frames"] / fps
    return out


def _stats(values) -> dict | None:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return None
    return {"mean": round(float(a.mean()), 3), "p10": round(float(np.percentile(a, 10)), 3),
            "median": round(float(np.median(a)), 3), "p90": round(float(np.percentile(a, 90)), 3),
            "max": round(float(a.max()), 3)}


def compute_summary(tracks: pd.DataFrame, ball: pd.DataFrame, video: dict, processing: dict) -> dict:
    n, fps = video["frames"], video["fps"]
    counts = per_frame_counts(tracks, n)
    durations = track_durations(tracks, fps)
    players = durations[durations["class"] == "player"]
    status = ball["source"].value_counts().reindex(BALL_SOURCES, fill_value=0)
    player_rows = tracks[tracks["class"] == "player"] if len(tracks) else tracks
    return {
        "video": video,
        "processing": processing,
        "people_per_frame": {c: _stats(counts[c]) for c in ("player", "referee")},
        "ball": {
            "frames": {s: int(status[s]) for s in BALL_SOURCES},
            "rate": {s: round(float(status[s]) / max(n, 1), 4) for s in BALL_SOURCES},
            "note": "Positions are image pixels and include camera motion.",
        },
        "track_ids": {
            "total": int(durations["track_id"].nunique()) if len(durations) else 0,
            "by_class": {c: int((durations["class"] == c).sum()) for c in ("player", "referee")},
            "note": "Track IDs, not players: ID switches and re-entries create new IDs.",
        },
        "teams": {
            "player_track_ids": {t: int((players["team"] == t).sum()) for t in ("A", "B", "unknown")},
            "player_frame_share": {t: round(float((player_rows["team"] == t).mean()), 4) if len(player_rows) else 0.0
                                   for t in ("A", "B", "unknown")},
        },
        "track_duration_seconds": _stats(durations["seconds"]) if len(durations) else None,
        "short_tracks": int((durations["seconds"] < config.SHORT_TRACK_SECONDS).sum()) if len(durations) else 0,
        "confidence": {c: _stats(tracks.loc[tracks["class"] == c, "confidence"]) if len(tracks) else None
                       for c in ("player", "referee")}
                      | {"ball": _stats(ball.loc[ball["source"] == "detected", "confidence"].dropna())},
    }

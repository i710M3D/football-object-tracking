"""Stage 5 tests: chart builders, metrics loading and an app start-up smoke test."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.visualization import charts

TRACKS = pd.DataFrame({"frame": [0, 0, 1, 2], "time_s": [0, 0, .1, .2], "track_id": [1, 2, 1, 1],
                       "class": ["player", "referee", "player", "player"], "team": ["A", "referee", "A", "A"],
                       "x1": 0, "y1": 0, "x2": 10, "y2": 20, "confidence": [.9, .8, .7, .9]})
BALL = pd.DataFrame({"frame": [0, 1, 2, 3], "time_s": [0, .1, .2, .3], "source": ["detected", "estimated", "lost", "detected"],
                     "x": [5, 6, None, 8], "y": [5, 6, None, 8], "confidence": [.5, None, None, .7]})
SUMMARY = {"teams": {"player_frame_share": {"A": .75, "B": .2, "unknown": .05},
                     "player_track_ids": {"A": 3, "B": 2, "unknown": 1}}}


def test_charts_build_from_pipeline_tables():
    assert [t.name for t in charts.counts_over_time(TRACKS, 4, 10).data] == ["players", "referees"]
    assert list(charts.counts_over_time(TRACKS, 4, 10).data[0].y) == [1, 1, 1, 0]
    assert list(charts.team_distribution(SUMMARY).data[0].x) == ["team A", "team B", "unknown"]
    assert len(charts.track_duration_histogram(TRACKS, 10).data) == 2
    assert [t.name for t in charts.ball_status(BALL, 10).data] == ["detected (2)", "estimated (1)", "lost (1)"]
    traj = charts.ball_trajectory(BALL, 100, 50, 10)
    assert sum(len(t.x) for t in traj.data) == 3 and tuple(traj.layout.yaxis.range) == (50, 0)


def test_metrics_loading_skips_missing_files(tmp_path: Path):
    m = {"test": {"images": 5, "per_class": {"ball": {"precision": .9, "recall": .8, "mAP50": .85, "mAP50-95": .5}}}}
    (tmp_path / "ball.json").write_text(json.dumps(m))
    loaded = charts.load_metrics({"ball": tmp_path / "ball.json", "people": tmp_path / "missing.json"})
    assert list(loaded) == ["ball"]
    table = charts.metrics_table(loaded)
    assert table.iloc[0]["class"] == "ball" and table.iloc[0]["mAP50"] == .85
    assert charts.metrics_table(loaded, "val").empty
    assert charts.load_metrics({"people": tmp_path / "missing.json"}) == {}


def test_app_starts_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).parents[1] / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("⚽")
    assert at.button[0].label == "Run"

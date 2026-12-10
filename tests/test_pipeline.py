"""Stage 4 tests: end-to-end process_video on a synthetic clip with a fake detector,
H.264 output, CSV/JSON/video agreement, annotator and analytics."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import pytest

from src.detection.detector import Detections
from src.pipeline import PipelineSettings, process_video
from src.tracking.ball_tracker import BallState
from src.tracking.tracker import Tracks
from src.utils import config
from src.visualization.analytics import compute_summary, per_frame_counts, track_durations
from src.visualization.annotator import Annotator

W, H, FPS, N = 320, 240, 10, 45
RED, BLUE, YELLOW = (40, 40, 220), (220, 60, 30), (0, 220, 255)


def _players(t):
    """(xyxy, BGR colour, class id) for frame t: two red, two blue, one referee."""
    return [([20 + 2 * t, 60, 40 + 2 * t, 110], RED, 0), ([60 + t, 130, 80 + t, 180], RED, 0),
            ([200 - t, 60, 220 - t, 110], BLUE, 0), ([240, 140 - t, 260, 190 - t], BLUE, 0),
            ([150, 90, 170, 140], YELLOW, 1)]


def _ball(t):
    return (100 + 3 * t, 200) if not 20 <= t < 23 else None  # 3-frame gap


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.mp4"
    gen = imageio_ffmpeg.write_frames(str(path), (W, H), fps=FPS, codec="libx264", macro_block_size=2,
                                      output_params=["-crf", "15"], ffmpeg_log_level="error")
    gen.send(None)
    for t in range(N):
        f = np.full((H, W, 3), (40, 140, 40), np.uint8)
        for (x1, y1, x2, y2), colour, _ in _players(t):
            cv2.rectangle(f, (x1, y1 + 8), (x2, y2), colour, -1)
        gen.send(np.ascontiguousarray(f[:, :, ::-1]))
    gen.close()
    return path


class FakeDetector:
    """Returns the synthetic ground truth for each successive frame."""

    def __init__(self):
        self.t = -1

    def __call__(self, frame):
        self.t += 1
        boxes = [p[0] for p in _players(self.t)]
        cls = [p[2] for p in _players(self.t)]
        conf = [0.9] * len(boxes)
        if (b := _ball(self.t)) is not None:
            boxes.append([b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4])
            cls.append(2)
            conf.append(0.6)
        return Detections(np.array(boxes, np.float32), np.array(cls, np.int64), np.array(conf, np.float32))


def _codec(path: Path) -> str:
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                       capture_output=True, text=True)
    m = re.search(r"Video: (\w+)", r.stderr)
    return m.group(1) if m else ""


def test_process_video_end_to_end(clip: Path, tmp_path: Path):
    out = tmp_path / "out"
    progress = []
    s = process_video(clip, out, progress_callback=lambda d, t: progress.append((d, t)), detector=FakeDetector())

    video = out / config.VIDEO_NAME
    tracks = pd.read_csv(out / config.TRACKS_CSV)
    ball = pd.read_csv(out / config.BALL_CSV)
    summary = json.loads((out / config.SUMMARY_JSON).read_text())

    # frame counts agree across CSV, JSON and video
    n_video, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
    assert summary["video"]["frames"] == N == len(ball) == n_video == s["processing"]["video_frames_written"]
    assert tracks["frame"].max() == N - 1 and set(ball["frame"]) == set(range(N))
    assert progress[-1] == (2 * N, 2 * N)  # analysis + rendering

    assert _codec(video) == "h264"  # plays in browsers, unlike OpenCV's mp4v

    # columns, classes and final teams
    assert list(tracks.columns) == ["frame", "time_s", "track_id", "class", "team", "x1", "y1", "x2", "y2", "confidence"]
    assert tracks.groupby("track_id")["team"].nunique().max() == 1      # one final team per track
    assert tracks.groupby("track_id")["class"].nunique().max() == 1     # and one class
    assert set(tracks.loc[tracks["class"] == "referee", "team"]) == {"referee"}
    player_teams = tracks[tracks["class"] == "player"].groupby("track_id")["team"].first()
    assert sorted(player_teams.value_counts().to_dict().items()) == [("A", 2), ("B", 2)]

    # ball: detected, then estimated through the gap
    assert ball.loc[ball["frame"].between(20, 22), "source"].tolist() == ["estimated"] * 3
    assert summary["ball"]["frames"]["detected"] == N - 3 and summary["ball"]["frames"]["lost"] == 0
    assert summary["track_ids"]["total"] == 5 and summary["track_ids"]["by_class"] == {"player": 4, "referee": 1}
    assert "not players" in summary["track_ids"]["note"]


def test_max_frames_and_no_video(clip: Path, tmp_path: Path):
    s = process_video(clip, tmp_path / "o", PipelineSettings(max_frames=12, write_video=False), detector=FakeDetector())
    assert s["video"]["frames"] == 12 == len(pd.read_csv(tmp_path / "o" / config.BALL_CSV))
    assert not (tmp_path / "o" / config.VIDEO_NAME).exists()


def test_bad_inputs(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        process_video(tmp_path / "missing.mp4", tmp_path / "o", detector=FakeDetector())
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="Cannot read video"):
        process_video(bad, tmp_path / "o", detector=FakeDetector())


def test_annotator_draws_on_copy_and_handles_empty():
    from src.pipeline import FrameResult

    frame = np.full((H, W, 3), (40, 140, 40), np.uint8)
    ann = Annotator(fps=FPS)
    empty = FrameResult(0, False, Tracks(), [], BallState("lost"), Detections())
    assert np.array_equal(ann.draw(frame, empty), frame)
    tr = Tracks(np.array([[10, 10, 40, 80]], np.float32), np.array([7]), np.array([0]), np.array([0.9], np.float32))
    for i, src in enumerate(["detected", "detected", "estimated"]):
        r = FrameResult(i, False, tr, ["A"], BallState(src, 100.0 + 5 * i, 150.0, 0.5), Detections())
        drawn = ann.draw(frame, r)
    assert not np.array_equal(drawn, frame) and frame[0, 0].tolist() == [40, 140, 40]


def test_analytics_on_small_tables():
    tracks = pd.DataFrame({"frame": [0, 0, 1, 2], "track_id": [1, 2, 1, 1], "class": ["player", "referee", "player", "player"],
                           "team": ["A", "referee", "A", "A"], "confidence": [0.9, 0.8, 0.7, 0.9]})
    counts = per_frame_counts(tracks, 4)
    assert counts["player"].tolist() == [1, 1, 1, 0] and counts["referee"].tolist() == [1, 0, 0, 0]
    d = track_durations(tracks, fps=2).set_index("track_id")
    assert d.loc[1, "frames"] == 3 and d.loc[1, "seconds"] == 1.5
    ball = pd.DataFrame({"source": ["detected", "estimated", "lost", "detected"], "confidence": [0.5, None, None, 0.7]})
    s = compute_summary(tracks, ball, {"frames": 4, "fps": 2}, {})
    assert s["ball"]["rate"] == {"detected": 0.5, "estimated": 0.25, "lost": 0.25}
    assert s["teams"]["player_track_ids"] == {"A": 1, "B": 0, "unknown": 0} and s["short_tracks"] == 1
    empty = compute_summary(tracks.iloc[0:0], ball, {"frames": 4, "fps": 2}, {})
    assert empty["track_ids"]["total"] == 0

"""Per-frame analysis: detect -> scene cut check -> track people -> teams -> ball.
Stage 4 adds process_video() (streaming, drawing, export) on top of FrameAnalyzer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.detection.detector import Detections, Detector, FINAL_ID, filter_by_class
from src.tracking.ball_tracker import BallState, BallTracker
from src.tracking.team_classifier import UNKNOWN, TeamClassifier
from src.tracking.tracker import PeopleTracker, SceneCutDetector, Tracks


@dataclass
class FrameResult:
    index: int
    scene_cut: bool
    tracks: Tracks
    teams: list[str]          # one per track; "referee" for referees
    ball: BallState
    detections: Detections    # per-class filtered detections, for reference


class FrameAnalyzer:
    def __init__(self, fps: float, frame_size: tuple[int, int], detector: Detector | None = None):
        """frame_size: (width, height)."""
        self.detector = detector or Detector()
        self.people = PeopleTracker(fps)
        self.teams = TeamClassifier(fps)
        self.ball = BallTracker(fps, frame_size[0])
        self.cuts = SceneCutDetector()
        self.index = -1

    def __call__(self, frame: np.ndarray) -> FrameResult:
        self.index += 1
        cut = self.cuts.is_cut(frame)
        if cut:
            self.people.reset()
            self.ball.reset()

        raw = self.detector(frame)
        tracks = self.people.update(raw.of_class("player", "referee"), frame.shape)
        players = tracks.class_id == FINAL_ID["player"]
        self.teams.update(frame, tracks.track_id[players], tracks.xyxy[players])
        teams = [self.teams.team_of(t) if p else "referee" for t, p in zip(tracks.track_id, players)]

        filtered = filter_by_class(raw)
        ball = self.ball.update(filtered.of_class("ball"), frame.shape)
        return FrameResult(self.index, cut, tracks, teams, ball, filtered)


__all__ = ["FrameAnalyzer", "FrameResult", "UNKNOWN"]

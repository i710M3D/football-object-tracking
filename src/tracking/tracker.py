"""ByteTrack on players and referees, fed from the detector's output (the people
model never runs twice), plus hard scene-cut detection.

Track IDs are unique for the whole video but not continuous across scene cuts:
after a cut every player gets a new ID.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from src.detection.detector import Detections
from src.utils import config


@dataclass
class Tracks:
    xyxy: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=np.float32))
    track_id: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    class_id: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))  # smoothed
    confidence: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.track_id)


def track_buffer_frames(fps: float, seconds: float = config.TRACK_BUFFER_SECONDS) -> int:
    return max(1, int(round(fps * seconds)))


class PeopleTracker:
    def __init__(self, fps: float, params: dict | None = None):
        self.fps = fps
        self.args = SimpleNamespace(**(params or config.BYTETRACK), track_buffer=track_buffer_frames(fps))
        self.tracker = BYTETracker(self.args)
        self.class_votes: dict[int, Counter] = defaultdict(Counter)

    def reset(self) -> None:
        """Drop all tracks (after a scene cut) but keep the ID counter, so new
        tracks never reuse an earlier ID."""
        ids = self.tracker._ids
        self.tracker = BYTETracker(self.args)
        self.tracker._ids = ids

    def update(self, dets: Detections, frame_shape: tuple[int, int]) -> Tracks:
        """dets: player and referee detections, low-confidence ones included."""
        data = np.hstack([dets.xyxy, dets.confidence[:, None], dets.class_id[:, None]]).astype(np.float32) \
            if len(dets) else np.empty((0, 6), dtype=np.float32)
        out = self.tracker.update(Boxes(data, frame_shape[:2]))
        if len(out) == 0:
            return Tracks()
        ids = out[:, 4].astype(np.int64)
        raw_cls = out[:, 6].astype(np.int64)
        smoothed = []
        for tid, c, idx in zip(ids, raw_cls, out[:, 7].astype(int)):
            # Vote only when this frame's detection was actually matched to the track.
            if 0 <= idx < len(dets):
                self.class_votes[int(tid)][int(dets.class_id[idx])] += 1
            votes = self.class_votes[int(tid)]
            smoothed.append(votes.most_common(1)[0][0] if votes else int(c))
        return Tracks(out[:, :4].astype(np.float32), ids, np.array(smoothed, dtype=np.int64),
                      out[:, 5].astype(np.float32))


class SceneCutDetector:
    """Flags a hard cut when consecutive frames' HSV histograms differ strongly."""

    def __init__(self, threshold: float = config.SCENE_CUT_THRESHOLD):
        self.threshold = threshold
        self.prev: np.ndarray | None = None

    @staticmethod
    def histogram(frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, config.SCENE_CUT_RESIZE, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        return cv2.normalize(hist, hist).flatten()

    def is_cut(self, frame: np.ndarray) -> bool:
        hist = self.histogram(frame)
        cut = self.prev is not None and \
            cv2.compareHist(self.prev, hist, cv2.HISTCMP_BHATTACHARYYA) > self.threshold
        self.prev = hist
        return bool(cut)

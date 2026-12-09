"""Single-ball tracking: best candidate by confidence and distance to the
prediction, constant-velocity Kalman filter (cv2.KalmanFilter), impossible jumps
rejected, position estimated for at most BALL_MAX_GAP_SECONDS, then lost.
Every position carries ``source = detected | estimated``; lost frames have none.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.detection.detector import Detections
from src.utils import config

DETECTED, ESTIMATED, LOST = "detected", "estimated", "lost"


@dataclass
class BallState:
    source: str                 # detected | estimated | lost
    x: float | None = None      # centre in image pixels
    y: float | None = None
    confidence: float | None = None


def _kalman(x: float, y: float) -> cv2.KalmanFilter:
    kf = cv2.KalmanFilter(4, 2)  # state x, y, vx, vy; measurement x, y
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.diag([1, 1, 10, 10]).astype(np.float32)
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4
    kf.errorCovPost = np.diag([10, 10, 100, 100]).astype(np.float32)
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return kf


class BallTracker:
    def __init__(self, fps: float, frame_width: int):
        self.max_gap = max(1, int(round(fps * config.BALL_MAX_GAP_SECONDS)))
        self.max_step = config.BALL_MAX_SPEED_FRAC * frame_width
        self.kf: cv2.KalmanFilter | None = None
        self.missed = 0

    def reset(self) -> None:
        self.kf, self.missed = None, 0

    def update(self, ball_dets: Detections, frame_shape: tuple[int, int] | None = None) -> BallState:
        """ball_dets: this frame's ball candidates (already filtered by confidence)."""
        centres = np.column_stack([(ball_dets.xyxy[:, 0] + ball_dets.xyxy[:, 2]) / 2,
                                   (ball_dets.xyxy[:, 1] + ball_dets.xyxy[:, 3]) / 2]) if len(ball_dets) else np.empty((0, 2))
        conf = ball_dets.confidence

        if self.kf is None:
            if len(conf) == 0:
                return BallState(LOST)
            i = int(np.argmax(conf))
            self.kf, self.missed = _kalman(*centres[i]), 0
            return BallState(DETECTED, float(centres[i, 0]), float(centres[i, 1]), float(conf[i]))

        pred = self.kf.predict()[:2, 0]
        gate = self.max_step * (self.missed + 1)  # the ball may have travelled during a gap
        if len(conf):
            dist = np.linalg.norm(centres - pred, axis=1)
            ok = dist <= gate  # farther candidates are impossible jumps (or another ball)
            if ok.any():
                score = np.where(ok, conf - config.BALL_DISTANCE_WEIGHT * dist / gate, -np.inf)
                i = int(np.argmax(score))
                self.kf.correct(centres[i].astype(np.float32).reshape(2, 1))
                self.missed = 0
                return BallState(DETECTED, float(centres[i, 0]), float(centres[i, 1]), float(conf[i]))

        self.missed += 1
        inside = frame_shape is None or (0 <= pred[0] < frame_shape[1] and 0 <= pred[1] < frame_shape[0])
        if self.missed > self.max_gap or not inside:
            self.reset()
            # A far candidate rejected as a jump may be the real ball: restart from it next frame.
            return BallState(LOST)
        return BallState(ESTIMATED, float(pred[0]), float(pred[1]))

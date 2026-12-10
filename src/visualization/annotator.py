"""Draw tracks, teams and the ball on a frame.

One fixed colour per category (team A, team B, unknown, referee, ball). The ball
trail is solid where the ball was detected and dotted where it was estimated; the
current ball is a filled circle when detected and a hollow one when estimated.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np
import supervision as sv

from src.utils import config

CATEGORIES = ("A", "B", "unknown", "referee")


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    c = sv.Color.from_hex(hex_colour)
    return c.b, c.g, c.r


class Annotator:
    def __init__(self, fps: float, trail_seconds: float = config.BALL_TRAIL_SECONDS):
        palette = sv.ColorPalette([sv.Color.from_hex(config.DRAW_COLORS[c]) for c in CATEGORIES])
        self.ellipse = sv.EllipseAnnotator(color=palette, thickness=2, color_lookup=sv.ColorLookup.CLASS)
        self.labels = sv.LabelAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS,
                                        text_color=sv.Color.BLACK, text_scale=config.DRAW_LABEL_SCALE,
                                        text_thickness=1, text_padding=3, text_position=sv.Position.BOTTOM_CENTER)
        self.ball_colour = _bgr(config.DRAW_COLORS["ball"])
        self.trail: deque = deque(maxlen=max(2, int(round(fps * trail_seconds))))

    def reset(self) -> None:
        self.trail.clear()

    def draw(self, frame: np.ndarray, result) -> np.ndarray:
        """frame: BGR image (drawn on a copy). result: src.pipeline.FrameResult."""
        out = frame.copy()
        if result.scene_cut:
            self.reset()
        tr = result.tracks
        if len(tr):
            cats = np.array([CATEGORIES.index(t) if t in CATEGORIES else 2 for t in result.teams], dtype=int)
            dets = sv.Detections(xyxy=tr.xyxy.astype(np.float32), class_id=cats, tracker_id=tr.track_id)
            out = self.ellipse.annotate(out, dets)
            out = self.labels.annotate(out, dets, labels=[f"{i}" for i in tr.track_id])
        self._draw_ball(out, result.ball)
        return out

    def _draw_ball(self, img: np.ndarray, ball) -> None:
        self.trail.append((ball.x, ball.y, ball.source) if ball.x is not None else None)
        pts = list(self.trail)
        for a, b in zip(pts, pts[1:]):
            if a is None or b is None:
                continue  # trail breaks where the ball was lost
            p, q = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
            if b[2] == "detected":
                cv2.line(img, p, q, self.ball_colour, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, q, 2, self.ball_colour, -1, cv2.LINE_AA)  # dotted when estimated
        if ball.x is not None:
            centre = (int(ball.x), int(ball.y))
            if ball.source == "detected":
                cv2.circle(img, centre, 6, self.ball_colour, -1, cv2.LINE_AA)
                cv2.circle(img, centre, 6, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                cv2.circle(img, centre, 7, self.ball_colour, 2, cv2.LINE_AA)

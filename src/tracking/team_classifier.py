"""Split players into two teams by shirt colour.

Torso crop -> pitch pixels masked out -> HSV features with hue as sin/cos weighted
by saturation (hue is circular, and meaningless on white, black or grey shirts).
K-Means (k=2) is fitted once on crops from the start of the video and then frozen,
so team labels never swap. Each track's team is the majority of its crop votes;
crops far from both centres vote ``unknown`` (often goalkeepers). Referees are
never passed in.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

from src.utils import config

UNKNOWN = "unknown"


def torso_crop(frame: np.ndarray, xyxy) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    w, h = x2 - x1, y2 - y1
    (fx1, fx2), (fy1, fy2) = config.TORSO_BOX["x"], config.TORSO_BOX["y"]
    H, W = frame.shape[:2]
    cx1, cx2 = int(max(0, x1 + fx1 * w)), int(min(W, x1 + fx2 * w))
    cy1, cy2 = int(max(0, y1 + fy1 * h)), int(min(H, y1 + fy2 * h))
    return frame[cy1:cy2, cx1:cx2]


def crop_feature(crop_bgr: np.ndarray) -> np.ndarray | None:
    """[mean s*cos(h), mean s*sin(h), mean s, mean v] over non-pitch pixels, or None."""
    if crop_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    pitch = cv2.inRange(hsv, np.array(config.PITCH_HSV_LOW), np.array(config.PITCH_HSV_HIGH)) > 0
    px = hsv[~pitch].astype(np.float32)
    if len(px) < config.TEAM_MIN_PIXELS:
        return None
    hue = px[:, 0] * (2 * np.pi / 180.0)
    s, v = px[:, 1] / 255.0, px[:, 2] / 255.0
    return np.array([np.mean(s * np.cos(hue)), np.mean(s * np.sin(hue)), s.mean(), v.mean()], dtype=np.float32)


class TeamClassifier:
    def __init__(self, fps: float, fit_seconds: float = config.TEAM_FIT_SECONDS,
                 min_crops: int = config.TEAM_FIT_MIN_CROPS, max_crops: int = config.TEAM_FIT_MAX_CROPS):
        self.fit_frames = max(1, int(round(fps * fit_seconds)))
        self.min_crops, self.max_crops = min_crops, max_crops
        self.kmeans: KMeans | None = None
        self.unknown_dist: float | None = None
        self.buffer: list[tuple[int, np.ndarray]] = []  # (track_id, feature) before fitting
        self.votes: dict[int, Counter] = defaultdict(Counter)
        self.frames_seen = 0

    @property
    def fitted(self) -> bool:
        return self.kmeans is not None

    def fit(self, features: np.ndarray) -> None:
        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=config.SEED).fit(features)
        # Stable naming: team A is the cluster with the lower hue-cos/sin angle.
        c = self.kmeans.cluster_centers_
        order = np.argsort(np.arctan2(c[:, 1], c[:, 0]))
        self.label_of = {int(order[0]): config.TEAM_LABELS[0], int(order[1]): config.TEAM_LABELS[1]}
        dists = np.min(self.kmeans.transform(features), axis=1)
        self.unknown_dist = config.TEAM_UNKNOWN_FACTOR * max(float(np.percentile(dists, 90)), 1e-6)

    def predict(self, feature: np.ndarray) -> str:
        d = self.kmeans.transform(feature[None])[0]
        k = int(np.argmin(d))
        return UNKNOWN if d[k] > self.unknown_dist else self.label_of[k]

    def update(self, frame: np.ndarray, track_ids, xyxy) -> None:
        """Add one frame of player tracks (no referees)."""
        self.frames_seen += 1
        for tid, box in zip(track_ids, xyxy):
            feat = crop_feature(torso_crop(frame, box))
            if feat is None:
                continue
            if self.fitted:
                self.votes[int(tid)][self.predict(feat)] += 1
            elif len(self.buffer) < self.max_crops:
                self.buffer.append((int(tid), feat))
        if not self.fitted and self.frames_seen >= self.fit_frames and len(self.buffer) >= self.min_crops:
            self.fit(np.stack([f for _, f in self.buffer]))
            for tid, feat in self.buffer:  # replay the fitting crops as votes
                self.votes[tid][self.predict(feat)] += 1
            self.buffer = []

    def team_of(self, track_id: int) -> str:
        votes = self.votes.get(int(track_id))
        return votes.most_common(1)[0][0] if votes else UNKNOWN

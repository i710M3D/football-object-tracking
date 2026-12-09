"""Run the people and ball models once each per frame and merge their output
into the final classes (0 player, 1 referee, 2 ball)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.utils import config

FINAL_ID = {name: i for i, name in config.FINAL_CLASSES.items()}


@dataclass
class Detections:
    xyxy: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=np.float32))
    class_id: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    confidence: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.class_id)

    def __getitem__(self, mask) -> "Detections":
        return Detections(self.xyxy[mask], self.class_id[mask], self.confidence[mask])

    @staticmethod
    def concat(parts: list["Detections"]) -> "Detections":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Detections()
        return Detections(np.concatenate([p.xyxy for p in parts]).astype(np.float32),
                          np.concatenate([p.class_id for p in parts]).astype(np.int64),
                          np.concatenate([p.confidence for p in parts]).astype(np.float32))

    def of_class(self, *names: str) -> "Detections":
        ids = [FINAL_ID[n] for n in names]
        return self[np.isin(self.class_id, ids)]


def model_class_map(model_names: dict[int, str]) -> dict[int, int]:
    """Model class ID -> final class ID, by name (the ball model's 0 becomes 2)."""
    out = {}
    for mid, name in model_names.items():
        final = config.CLASS_NAME_ALIASES.get(str(name).strip().lower())
        if final is None:
            raise ValueError(f"Model class '{name}' has no final class; check the weights.")
        out[int(mid)] = FINAL_ID[final]
    return out


def _np(x) -> np.ndarray:
    return np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x)


def filter_by_class(dets: Detections, thresholds: dict[str, float] | None = None) -> Detections:
    """Keep each detection whose confidence reaches its class threshold."""
    thresholds = thresholds or config.CLASS_CONF
    min_conf = np.array([thresholds[config.FINAL_CLASSES[int(c)]] for c in dets.class_id], dtype=np.float32)
    return dets[dets.confidence >= min_conf] if len(dets) else dets


class Detector:
    """Both models at DETECT_IMGSZ and a low confidence; per-class filtering is separate."""

    def __init__(self, people_weights: Path | str = config.PEOPLE_WEIGHTS,
                 ball_weights: Path | str = config.BALL_WEIGHTS, imgsz: int = config.DETECT_IMGSZ,
                 conf: float = config.DETECT_CONF, device: str | None = None, models: list | None = None):
        if models is None:
            from ultralytics import YOLO

            for w in (people_weights, ball_weights):
                if not Path(w).exists():
                    raise FileNotFoundError(f"Weights not found: {w}. Put the trained models in models/.")
            models = [YOLO(str(people_weights)), YOLO(str(ball_weights))]
        self.models = models
        self.maps = [model_class_map(m.names) for m in models]
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def __call__(self, frame: np.ndarray) -> Detections:
        """frame: BGR image as read by OpenCV. Returns merged detections (may be empty)."""
        parts = []
        for k, (model, cmap) in enumerate(zip(self.models, self.maps)):
            agnostic = config.PEOPLE_AGNOSTIC_NMS and k == 0  # model 0 is the people model
            res = model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                agnostic_nms=agnostic, verbose=False)[0]
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            cls, xyxy, conf = _np(boxes.cls).astype(int), _np(boxes.xyxy), _np(boxes.conf)
            parts.append(Detections(xyxy.astype(np.float32), np.array([cmap[c] for c in cls], dtype=np.int64),
                                    conf.astype(np.float32)))
        return Detections.concat(parts)

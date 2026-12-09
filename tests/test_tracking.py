"""Stage 3 tests on synthetic inputs: detector merging, empty frames, stable IDs,
class smoothing, scene cuts, team separation, ball gaps and reset."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from ultralytics.engine.results import Boxes

from src.detection.detector import Detections, Detector, filter_by_class, model_class_map
from src.tracking.ball_tracker import DETECTED, ESTIMATED, LOST, BallTracker
from src.tracking.team_classifier import UNKNOWN, TeamClassifier, crop_feature
from src.tracking.tracker import PeopleTracker, SceneCutDetector, track_buffer_frames
from src.utils import config

SHAPE = (720, 1280, 3)


# ------------------------------------------------------------------ detector
class _FakeResult:
    def __init__(self, rows):
        self.boxes = Boxes(np.array(rows, dtype=np.float32).reshape(-1, 6), SHAPE[:2])


class _FakeModel:
    def __init__(self, names, rows):
        self.names, self.rows = names, rows

    def predict(self, frame, **kw):
        assert kw["imgsz"] == 1280 and kw["conf"] == config.DETECT_CONF
        return [_FakeResult(self.rows)]


def test_detector_merges_and_remaps_by_name():
    people = _FakeModel({0: "player", 1: "referee"}, [[0, 0, 10, 30, 0.9, 0], [20, 0, 30, 30, 0.5, 1]])
    ball = _FakeModel({0: "ball"}, [[50, 50, 60, 60, 0.12, 0]])
    d = Detector(models=[people, ball])(np.zeros(SHAPE, np.uint8))
    assert d.class_id.tolist() == [0, 1, 2]
    assert d.xyxy.shape == (3, 4) and d.confidence.dtype == np.float32
    kept = filter_by_class(d, {"player": 0.3, "referee": 0.6, "ball": 0.1})
    assert kept.class_id.tolist() == [0, 2]  # referee below its threshold, ball above its lower one


def test_detector_empty_frame_returns_empty_arrays():
    d = Detector(models=[_FakeModel({0: "player", 1: "referee"}, []), _FakeModel({0: "ball"}, [])])(
        np.zeros(SHAPE, np.uint8))
    assert len(d) == 0 and d.xyxy.shape == (0, 4) and d.class_id.shape == (0,) and d.confidence.shape == (0,)
    assert len(filter_by_class(d)) == 0 and len(d.of_class("ball")) == 0


def test_model_class_map_rejects_unknown_name():
    assert model_class_map({0: "ball"}) == {0: 2}
    with pytest.raises(ValueError):
        model_class_map({0: "coach"})


# ------------------------------------------------------------------ people tracker
def _dets(boxes, cls=None, conf=0.9):
    n = len(boxes)
    return Detections(np.array(boxes, np.float32).reshape(-1, 4),
                      np.array(cls if cls is not None else [0] * n, np.int64),
                      np.full(n, conf, np.float32))


def _moving_boxes(t):
    return [[100 + 3 * t, 200, 140 + 3 * t, 300], [400, 150 + 2 * t, 440, 250 + 2 * t], [800 - 4 * t, 400, 840 - 4 * t, 500]]


def test_track_buffer_from_fps():
    assert track_buffer_frames(25, 1.0) == 25 and track_buffer_frames(50, 1.0) == 50


def test_stable_ids_on_synthetic_motion_and_empty_frames():
    tr = PeopleTracker(fps=25)
    assert len(tr.update(_dets([]), SHAPE)) == 0
    ids = []
    for t in range(60):
        if 30 <= t < 35:  # short occlusion: all boxes missing
            assert len(tr.update(_dets([]), SHAPE)) == 0
            continue
        out = tr.update(_dets(_moving_boxes(t)), SHAPE)
        if t >= 2:  # tracks confirm after their first frames
            ids.append(tuple(sorted(out.track_id.tolist())))
    assert len(set(ids)) == 1 and len(ids[0]) == 3  # same three IDs before and after the gap


def test_class_majority_vote_stops_flicker():
    tr = PeopleTracker(fps=25)
    for t in range(20):
        cls = [1] if t == 15 else [0]  # one frame mislabelled as referee
        out = tr.update(_dets([[100 + t, 100, 140 + t, 200]], cls), SHAPE)
        if len(out):
            assert out.class_id.tolist() == [0]


def test_reset_after_cut_gives_new_unique_ids():
    tr = PeopleTracker(fps=25)
    for t in range(5):
        before = set(tr.update(_dets(_moving_boxes(t)), SHAPE).track_id.tolist())
    tr.reset()
    for t in range(5):
        after = set(tr.update(_dets(_moving_boxes(t)), SHAPE).track_id.tolist())
    assert before and after and not (before & after)


# ------------------------------------------------------------------ scene cuts
def test_scene_cut_detection():
    rng = np.random.default_rng(0)
    pitch = np.full(SHAPE, (40, 140, 40), np.uint8)
    noisy = np.clip(pitch.astype(int) + rng.integers(-8, 9, SHAPE), 0, 255).astype(np.uint8)
    crowd = np.full(SHAPE, (60, 60, 200), np.uint8)
    sc = SceneCutDetector()
    assert [sc.is_cut(f) for f in (pitch, pitch, noisy, crowd, crowd)] == [False, False, False, True, False]


# ------------------------------------------------------------------ teams
def _player_frame(players):
    """players: list of (xyxy, BGR shirt colour) on a green pitch."""
    frame = np.full(SHAPE, (40, 140, 40), np.uint8)
    for (x1, y1, x2, y2), colour in players:
        cv2.rectangle(frame, (x1, y1 + 10), (x2, y2), colour, -1)
    return frame


def _hsv_bgr(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


RED_A, RED_B, BLUE, YELLOW = _hsv_bgr(2, 220, 200), _hsv_bgr(177, 220, 200), _hsv_bgr(115, 220, 200), _hsv_bgr(30, 230, 230)


def test_hue_is_circular():
    a, b = crop_feature(np.full((20, 10, 3), RED_A, np.uint8)), crop_feature(np.full((20, 10, 3), RED_B, np.uint8))
    c = crop_feature(np.full((20, 10, 3), BLUE, np.uint8))
    assert np.linalg.norm(a - b) < 0.2 < np.linalg.norm(a - c)  # hue 2 and 177 are both red


def test_pitch_only_crop_gives_no_feature():
    assert crop_feature(np.full((20, 10, 3), (40, 140, 40), np.uint8)) is None


def test_team_separation_frozen_and_unknown():
    boxes = [[100 + 60 * i, 200, 140 + 60 * i, 300] for i in range(10)]
    colours = [RED_A if i % 2 == 0 else RED_B for i in range(5)] + [BLUE] * 5
    ids = list(range(1, 11))
    tc = TeamClassifier(fps=10, fit_seconds=1.0, min_crops=20)
    frame = _player_frame(list(zip(boxes, colours)))
    for _ in range(10):
        tc.update(frame, ids, boxes)
    assert tc.fitted
    centres = tc.kmeans.cluster_centers_.copy()
    red, blue = {tc.team_of(i) for i in ids[:5]}, {tc.team_of(i) for i in ids[5:]}
    assert len(red) == 1 and len(blue) == 1 and red != blue and UNKNOWN not in red | blue

    keeper = [[900, 400, 940, 500]]
    for _ in range(5):
        tc.update(_player_frame([(keeper[0], YELLOW)] + list(zip(boxes, colours))), [99] + ids, keeper + boxes)
    assert tc.team_of(99) == UNKNOWN                      # far from both centres
    assert np.array_equal(tc.kmeans.cluster_centers_, centres)  # frozen: labels cannot swap
    assert {tc.team_of(i) for i in ids[:5]} == red


def test_team_not_fitted_before_enough_frames():
    tc = TeamClassifier(fps=10, fit_seconds=2.0, min_crops=5)
    box = [[100, 200, 140, 300]]
    for _ in range(5):
        tc.update(_player_frame([(box[0], BLUE)]), [1], box)
    assert not tc.fitted and tc.team_of(1) == UNKNOWN


# ------------------------------------------------------------------ ball
def _ball(x, y, conf=0.8):
    return Detections(np.array([[x - 6, y - 6, x + 6, y + 6]], np.float32), np.array([2]), np.array([conf], np.float32))


def test_ball_gap_estimate_then_lost_then_reacquired():
    bt = BallTracker(fps=10, frame_width=1280)  # max gap 5 frames
    for t in range(10):
        s = bt.update(_ball(100 + 10 * t, 300), SHAPE)
        assert s.source == DETECTED
    sources, xs = [], []
    for t in range(10, 17):
        s = bt.update(Detections(), SHAPE)
        sources.append(s.source)
        xs.append(s.x)
    assert sources == [ESTIMATED] * 5 + [LOST, LOST]
    assert xs[0] == pytest.approx(200, abs=15) and xs[4] > xs[0]  # keeps moving along the trajectory
    s = bt.update(_ball(900, 500), SHAPE)
    assert s.source == DETECTED and s.x == pytest.approx(900)


def test_ball_rejects_impossible_jump_and_prefers_near_candidate():
    bt = BallTracker(fps=25, frame_width=1280)  # gate about 77 px per frame
    for t in range(5):
        bt.update(_ball(300 + 5 * t, 300), SHAPE)
    s = bt.update(_ball(1100, 600, conf=0.95), SHAPE)
    assert s.source == ESTIMATED  # far, confident detection rejected
    both = Detections.concat([_ball(1100, 600, conf=0.95), _ball(332, 300, conf=0.3)])
    s = bt.update(both, SHAPE)
    assert s.source == DETECTED and s.x == pytest.approx(332)


def test_ball_reset_clears_state():
    bt = BallTracker(fps=25, frame_width=1280)
    bt.update(_ball(300, 300), SHAPE)
    bt.reset()
    assert bt.update(Detections(), SHAPE).source == LOST
    s = bt.update(_ball(1000, 100), SHAPE)  # no jump check right after a reset
    assert s.source == DETECTED

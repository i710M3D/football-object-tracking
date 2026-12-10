"""Video pipeline: detect -> scene cut check -> track people -> teams -> ball ->
draw -> export. Used by the CLI and the dashboard.

Usage:  python -m src.pipeline INPUT.mp4 [--out DIR] [--device 0|cpu] [--max-frames N]
Outputs in DIR: annotated.mp4 (H.264), tracks.csv, ball.csv, summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from src.detection.detector import Detections, Detector, FINAL_ID, filter_by_class
from src.tracking.ball_tracker import BallState, BallTracker
from src.tracking.team_classifier import UNKNOWN, TeamClassifier
from src.tracking.tracker import PeopleTracker, SceneCutDetector, Tracks
from src.utils import config
from src.utils.helpers import write_json

ProgressCallback = Callable[[int, int], None]  # (steps done, total steps or 0 if unknown); analysis then rendering


@dataclass
class FrameResult:
    index: int
    scene_cut: bool
    tracks: Tracks
    teams: list[str]          # one per track; "referee" for referees; live (running) team vote
    ball: BallState
    detections: Detections    # per-class filtered detections, for reference


class FrameAnalyzer:
    def __init__(self, fps: float, frame_size: tuple[int, int], detector: Detector | None = None,
                 class_conf: dict | None = None):
        """frame_size: (width, height)."""
        self.detector = detector or Detector()
        self.class_conf = class_conf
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

        filtered = filter_by_class(raw, self.class_conf)
        ball = self.ball.update(filtered.of_class("ball"), frame.shape)
        return FrameResult(self.index, cut, tracks, teams, ball, filtered)


# ------------------------------------------------------------------ video I/O
@dataclass
class PipelineSettings:
    device: str | None = None          # e.g. "0" or "cpu"; None lets Ultralytics choose
    max_frames: int | None = None      # process only the first N frames
    write_video: bool = True
    class_conf: dict | None = None     # per-class thresholds; defaults to config.CLASS_CONF


class H264Writer:
    """Streams BGR frames to an H.264 MP4 through imageio-ffmpeg."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float):
        import imageio_ffmpeg

        self.gen = imageio_ffmpeg.write_frames(
            str(path), size, fps=fps, codec=config.VIDEO_CODEC, quality=None, pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p", macro_block_size=2, output_params=config.VIDEO_OUTPUT_PARAMS,
            ffmpeg_log_level="error")
        self.gen.send(None)
        self.frames = 0

    def write(self, frame_bgr: np.ndarray) -> None:
        self.gen.send(np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        self.frames += 1

    def close(self) -> None:
        self.gen.close()


def open_video(path: Path) -> tuple[cv2.VideoCapture, dict]:
    if not Path(path).exists():
        raise FileNotFoundError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    ok, first = cap.read()
    if not cap.isOpened() or not ok:
        cap.release()
        raise ValueError(f"Cannot read video frames from {Path(path).name}; is it a valid video file?")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fps = cap.get(cv2.CAP_PROP_FPS)
    meta = {"name": Path(path).name, "fps": float(fps) if fps and fps > 0 else 25.0,
            "width": first.shape[1], "height": first.shape[0],
            "frames_reported": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)}
    return cap, meta


TRACK_COLUMNS = ["frame", "time_s", "track_id", "class", "team", "x1", "y1", "x2", "y2", "confidence"]
BALL_COLUMNS = ["frame", "time_s", "source", "x", "y", "confidence"]


def process_video(input_path: Path | str, output_dir: Path | str, settings: PipelineSettings | None = None,
                  progress_callback: ProgressCallback | None = None, detector: Detector | None = None) -> dict:
    """Stream the video frame by frame (never fully in memory) and write
    annotated.mp4, tracks.csv, ball.csv and summary.json. Returns the summary."""
    from src.visualization.analytics import compute_summary

    settings = settings or PipelineSettings()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap, meta = open_video(Path(input_path))
    fps = meta["fps"]
    total = meta["frames_reported"]
    if settings.max_frames:
        total = min(total, settings.max_frames) if total else settings.max_frames

    analyzer = FrameAnalyzer(fps, (meta["width"], meta["height"]),
                             detector=detector or Detector(device=settings.device), class_conf=settings.class_conf)
    steps = 2 if settings.write_video else 1  # progress covers analysis and, if any, rendering
    t0 = time.time()
    n = 0
    cut_frames: list[int] = []
    # Pass 1: analyse and write the per-frame tables.
    try:
        with open(out / config.TRACKS_CSV, "w", newline="") as ft, open(out / config.BALL_CSV, "w", newline="") as fb:
            tw, bw = csv.writer(ft), csv.writer(fb)
            tw.writerow(TRACK_COLUMNS)
            bw.writerow(BALL_COLUMNS)
            while settings.max_frames is None or n < settings.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                r = analyzer(frame)
                t = round(r.index / fps, 4)
                if r.scene_cut:
                    cut_frames.append(r.index)
                for tid, c, team, box, conf in zip(r.tracks.track_id, r.tracks.class_id, r.teams,
                                                   r.tracks.xyxy, r.tracks.confidence):
                    tw.writerow([r.index, t, int(tid), config.FINAL_CLASSES[int(c)], team,
                                 *(round(float(v), 1) for v in box), round(float(conf), 4)])
                b = r.ball
                bw.writerow([r.index, t, b.source,
                             "" if b.x is None else round(b.x, 1), "" if b.y is None else round(b.y, 1),
                             "" if b.confidence is None else round(b.confidence, 4)])
                n += 1
                if progress_callback:
                    progress_callback(n, total * steps)
    finally:
        cap.release()
    if n == 0:
        raise ValueError(f"No frames could be read from {meta['name']}")

    # One class and one team per track: the majority over the whole video, so a
    # track keeps the same label and colour from its first frame to its last.
    tracks = pd.read_csv(out / config.TRACKS_CSV)
    final_class = {tid: config.FINAL_CLASSES[v.most_common(1)[0][0]]
                   for tid, v in analyzer.people.class_votes.items() if v}
    tracks["class"] = tracks["track_id"].map(final_class).fillna(tracks["class"])
    is_player = tracks["class"] == "player"
    tracks.loc[is_player, "team"] = tracks.loc[is_player, "track_id"].map(analyzer.teams.team_of)
    tracks.loc[~is_player, "team"] = "referee"
    tracks.to_csv(out / config.TRACKS_CSV, index=False)
    ball = pd.read_csv(out / config.BALL_CSV)

    # Pass 2: draw the final labels on a second read of the video.
    written = 0
    if settings.write_video:
        written = _render(Path(input_path), out / config.VIDEO_NAME, meta, n, tracks, ball, set(cut_frames),
                          lambda i: progress_callback(n + i, total * steps) if progress_callback else None)
    elapsed = time.time() - t0

    video = {k: meta[k] for k in ("name", "fps", "width", "height")} | {
        "frames": n, "duration_s": round(n / fps, 3), "scene_cuts": len(cut_frames)}
    processing = {"seconds": round(elapsed, 2), "fps": round(n / elapsed, 2), "device": settings.device or "auto",
                  "video_frames_written": written}
    summary = compute_summary(tracks, ball, video, processing)
    write_json(out / config.SUMMARY_JSON, summary)
    return summary


def _render(input_path: Path, out_path: Path, meta: dict, n: int, tracks: pd.DataFrame, ball: pd.DataFrame,
            cut_frames: set[int], progress: Callable[[int], None]) -> int:
    """Re-read the first n frames and draw the final per-track labels on them."""
    from src.visualization.annotator import Annotator

    cls_id = {name: i for i, name in config.FINAL_CLASSES.items()}
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    ball_rows = ball.set_index("frame")
    annotator = Annotator(meta["fps"])
    writer = H264Writer(out_path, (meta["width"], meta["height"]), meta["fps"])
    cap = cv2.VideoCapture(str(input_path))
    try:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            g = by_frame.get(i)
            if g is None:
                tr, teams = Tracks(), []
            else:
                tr = Tracks(g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), g["track_id"].to_numpy(np.int64),
                            g["class"].map(cls_id).to_numpy(np.int64), g["confidence"].to_numpy(np.float32))
                teams = g["team"].tolist()
            b = ball_rows.loc[i]
            state = BallState(b["source"], None if pd.isna(b["x"]) else float(b["x"]),
                              None if pd.isna(b["y"]) else float(b["y"]),
                              None if pd.isna(b["confidence"]) else float(b["confidence"]))
            writer.write(annotator.draw(frame, FrameResult(i, i in cut_frames, tr, teams, state, Detections())))
            progress(i + 1)
    finally:
        cap.release()
        writer.close()
    return writer.frames


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Detect, track and annotate a football video.")
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, help="output folder (default: outputs/videos/<video name>)")
    ap.add_argument("--device", help="0 for the first GPU, or cpu")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--no-video", action="store_true", help="skip the annotated MP4")
    a = ap.parse_args(argv)
    out = a.out or config.OUTPUTS_DIR / "videos" / a.input.stem

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"\r{done}/{total or '?'} frames", end="", flush=True)

    s = process_video(a.input, out, PipelineSettings(device=a.device, max_frames=a.max_frames,
                                                      write_video=not a.no_video), progress)
    print(f"\n{s['video']['frames']} frames in {s['processing']['seconds']} s "
          f"({s['processing']['fps']} fps) -> {out}")
    print(json.dumps({"ball": s["ball"]["frames"], "track_ids": s["track_ids"]["total"]}))


if __name__ == "__main__":
    main()


__all__ = ["FrameAnalyzer", "FrameResult", "PipelineSettings", "process_video", "UNKNOWN"]

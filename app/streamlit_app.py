"""Streamlit dashboard: run the pipeline on a video and explore the results.

Run from the project root:  streamlit run app/streamlit_app.py
All processing lives in src/; this file only handles the UI.
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

from src.detection.detector import Detector  # noqa: E402
from src.pipeline import PipelineSettings, process_video  # noqa: E402
from src.utils import config  # noqa: E402
from src.visualization import charts  # noqa: E402

st.set_page_config(page_title="Football detection & tracking", page_icon="⚽", layout="wide")


@st.cache_resource(show_spinner="Loading models…")
def load_detector(device: str | None) -> Detector:
    return Detector(device=device)


def gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def sample_videos() -> list[Path]:
    d = config.SAMPLE_VIDEOS_DIR
    return sorted(p for p in d.iterdir() if p.suffix.lower() in config.VIDEO_EXTENSIONS) if d.is_dir() else []


def clear_previous_run() -> None:
    old = st.session_state.pop("result", None)
    if old:
        shutil.rmtree(old["work_dir"], ignore_errors=True)


def run(video_path: Path, work_dir: Path, settings: PipelineSettings) -> None:
    bar = st.progress(0.0, text="Starting…")

    def progress(done: int, total: int) -> None:
        if total:
            stage = "Analysing" if done <= total / 2 else "Rendering video"
            bar.progress(min(done / total, 1.0), text=f"{stage}… {done}/{total}")

    out = work_dir / "results"
    summary = process_video(video_path, out, settings, progress, detector=load_detector(settings.device))
    bar.progress(1.0, text="Done")
    st.session_state["result"] = {
        "work_dir": str(work_dir), "out": str(out), "summary": summary,
        "tracks": pd.read_csv(out / config.TRACKS_CSV), "ball": pd.read_csv(out / config.BALL_CSV),
    }


def results_zip(out: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in (config.VIDEO_NAME, config.TRACKS_CSV, config.BALL_CSV, config.SUMMARY_JSON):
            if (out / name).exists():
                z.write(out / name, name)
    return buf.getvalue()


# ---------------------------------------------------------------------------- sidebar
st.title("⚽ Football detection & tracking")
st.caption("YOLO11n detection · ByteTrack tracking · shirt-colour team split · Kalman ball tracking")

missing = [p.name for p in (config.PEOPLE_WEIGHTS, config.BALL_WEIGHTS) if not p.exists()]

with st.sidebar:
    st.header("1. Video")
    samples = sample_videos()
    source = st.radio("Source", ["Upload", "Sample"] if samples else ["Upload"], horizontal=True)
    upload, sample = None, None
    if source == "Upload":
        upload = st.file_uploader("Match video (10–30 s works best)", type=[e[1:] for e in config.VIDEO_EXTENSIONS])
    else:
        sample = st.selectbox("Sample video", samples, format_func=lambda p: p.name)

    st.header("2. Settings")
    devices = (["GPU", "CPU"] if gpu_available() else ["CPU"])
    device = st.radio("Device", devices, horizontal=True, help="GPU is several times faster.")
    limit = st.number_input("Process at most (seconds, 0 = whole video)", min_value=0, value=30, step=5)
    ball_conf = st.slider("Ball confidence threshold", 0.05, 0.9, float(config.CLASS_CONF["ball"]), 0.05,
                          help="Lower finds more balls but adds false detections.")
    run_clicked = st.button("Run", type="primary", width="stretch",
                   disabled=bool(missing) or (upload is None and sample is None))

if missing:
    st.error(f"Model weights not found: {', '.join(missing)}. Put the trained models in the `models/` folder.")

if run_clicked:
    clear_previous_run()
    work = Path(tempfile.mkdtemp(prefix="football_"))
    if upload is not None:
        video = work / Path(upload.name).name
        video.write_bytes(upload.getbuffer())
    else:
        video = sample
    fps_guess = 25.0
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        fps_guess = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
    except Exception:
        pass
    settings = PipelineSettings(device="0" if device == "GPU" else "cpu",
                                max_frames=int(limit * fps_guess) if limit else None,
                                class_conf={**config.CLASS_CONF, "ball": ball_conf})
    try:
        run(video, work, settings)
    except (FileNotFoundError, ValueError) as e:
        shutil.rmtree(work, ignore_errors=True)
        st.error(str(e))
    except Exception as e:  # keep the app alive and say what happened
        shutil.rmtree(work, ignore_errors=True)
        st.error(f"Processing failed: {type(e).__name__}: {e}")

# ---------------------------------------------------------------------------- results
res = st.session_state.get("result")
metrics = charts.load_metrics()
tab_names = ["Video", "Analytics"] + (["Model"] if metrics else [])
tabs = dict(zip(tab_names, st.tabs(tab_names)))

with tabs["Video"]:
    if not res:
        st.info("Choose a video in the sidebar and press **Run**.")
    else:
        s, out = res["summary"], Path(res["out"])
        v, p = s["video"], s["processing"]
        c = st.columns(4)
        c[0].metric("Frames", f"{v['frames']}", f"{v['duration_s']:.1f} s")
        c[1].metric("Track IDs", s["track_ids"]["total"], help=s["track_ids"]["note"])
        c[2].metric("Ball detected", f"{s['ball']['rate']['detected']:.0%}",
                    help="Share of frames with a detected ball; the rest are estimated or lost.")
        c[3].metric("Speed", f"{p['fps']:.1f} fps", f"{p['seconds']:.0f} s total", delta_color="off")
        if (out / config.VIDEO_NAME).exists():
            st.video(str(out / config.VIDEO_NAME))
        st.caption("Ellipses: blue = team A, red = team B, grey = unknown, yellow = referee. "
                   "Ball: filled when detected, hollow when estimated. Team colours are labels, not shirt colours.")
        d = st.columns(5)
        d[0].download_button("Video (MP4)", (out / config.VIDEO_NAME).read_bytes(), config.VIDEO_NAME, "video/mp4")
        d[1].download_button("tracks.csv", (out / config.TRACKS_CSV).read_bytes(), config.TRACKS_CSV, "text/csv")
        d[2].download_button("ball.csv", (out / config.BALL_CSV).read_bytes(), config.BALL_CSV, "text/csv")
        d[3].download_button("summary.json", json.dumps(s, indent=2), config.SUMMARY_JSON, "application/json")
        d[4].download_button("All (zip)", results_zip(out), "results.zip", "application/zip")

with tabs["Analytics"]:
    if not res:
        st.info("Run a video to see its analytics.")
    else:
        s, tracks, ball = res["summary"], res["tracks"], res["ball"]
        v = s["video"]
        st.plotly_chart(charts.counts_over_time(tracks, v["frames"], v["fps"]), width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(charts.team_distribution(s), width="stretch")
        b.plotly_chart(charts.track_duration_histogram(tracks, v["fps"]), width="stretch")
        st.plotly_chart(charts.ball_status(ball, v["fps"]), width="stretch")
        st.plotly_chart(charts.ball_trajectory(ball, v["width"], v["height"], v["fps"]), width="stretch")
        st.caption("Track IDs are not players: ID switches and re-entries create new IDs. Ball positions are image "
                   "pixels and include camera motion. No possession, speed or distance is computed.")
        with st.expander("Data tables"):
            st.dataframe(tracks, width="stretch", height=250)
            st.dataframe(ball, width="stretch", height=250)

if "Model" in tabs:
    with tabs["Model"]:
        split = st.radio("Split", ["test", "val"], horizontal=True,
                         help="Test is the held-out split, evaluated once after training.")
        st.dataframe(charts.metrics_table(metrics, split).style.format(
            {"precision": "{:.3f}", "recall": "{:.3f}", "mAP50": "{:.3f}", "mAP50-95": "{:.3f}"}),
            width="stretch", hide_index=True)
        st.caption("YOLO11n at imgsz 1280, trained on Kaggle. Test images come from the same broadcast as training, "
                   "so scores on other matches will be lower (e.g. a referee kit never seen in training).")

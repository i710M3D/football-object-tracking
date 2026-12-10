"""All project settings. Paths are relative to the repository root."""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# ---------------------------------------------------------------- classes
FINAL_CLASSES: dict[int, str] = {0: "player", 1: "referee", 2: "ball"}

# Source class name (lower-cased, stripped) -> final class name.
# Mapping is always by name, never by source ID. Unknown names raise an error.
CLASS_NAME_ALIASES: dict[str, str] = {
    "player": "player",
    "players": "player",
    "goalkeeper": "player",
    "goalkeepers": "player",
    "goalie": "player",
    "referee": "referee",
    "referees": "referee",
    "ball": "ball",
    "football": "ball",
}

# Training targets: final class name -> target class ID.
TARGETS: dict[str, dict[str, int]] = {
    "people": {"player": 0, "referee": 1},
    "ball": {"ball": 0},
}

# ---------------------------------------------------------------- data pipeline
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
SPLIT_MAX_ATTEMPTS = 200  # reseed attempts until every split holds every class

# Boxes may stick out of the image by this much (normalised) and are clipped;
# coordinates further out make the line malformed.
CLIP_TOLERANCE = 0.02
MIN_BOX_SIZE_PX = 1.0  # boxes narrower or shorter than this after clipping are dropped

# Near-duplicate detection: difference hash of HASH_SIZE x HASH_SIZE bits.
HASH_SIZE = 16
NEAR_DUP_MAX_HAMMING = 10  # of HASH_SIZE**2 bits

# Roboflow names files "<original>_<ext>.rf.<hash>.<ext>"; the original name groups copies.
ROBOFLOW_SEPARATOR = ".rf."
# Regex with a named group "match" that extracts a match/video id from the original
# name. None when filenames carry no such information (true for the current dataset).
MATCH_ID_REGEX: str | None = None
# Frame number in the original name. Images from the same match whose frame numbers fall
# in the same block of TEMPORAL_BLOCK_FRAMES are grouped, so neighbouring video frames
# never straddle splits. Set the regex to None to disable.
FRAME_NUMBER_REGEX: str | None = r"frame_(?P<frame>\d+)"
TEMPORAL_BLOCK_FRAMES = 1400  # current export samples every 70 frames -> 20 images per block

BALL_BACKGROUND_SAMPLES = 24  # thumbnails on the no-ball sample sheet
CONTACT_SHEET_PER_CLASS = 12

# ---------------------------------------------------------------- training (Stage 2)
TRAINING_DIR = OUTPUTS_DIR / "training"  # Ultralytics run folders
PRETRAINED_WEIGHTS = "yolo11n.pt"
WEIGHTS_NAME = "best_{target}_YOLO.pt"

TRAIN_ARGS: dict = {
    "imgsz": 1280,
    "epochs": 100,
    "patience": 20,
    "batch": -1,          # AutoBatch, single GPU only
    "optimizer": "auto",  # Ultralytics default
    "fliplr": 0.5,
    "flipud": 0.0,
    "mosaic": 1.0,
    "hsv_h": 0.015,       # small hue shift
    "hsv_s": 0.5,         # moderate
    "hsv_v": 0.4,         # moderate
    "save_period": 5,     # extra epoch checkpoints, for Kaggle's time limit
    "seed": SEED,
    "deterministic": True,
    "plots": True,
}

# SMOKE_TEST: 1 epoch on a small subset of the same splits.
SMOKE_EPOCHS = 1
SMOKE_IMAGES = {"train": 32, "val": 8, "test": 8}

# ---------------------------------------------------------------- Kaggle
REPO_URL = "https://github.com/i710M3D/football-object-tracking"
REPO_REF = "v0.2.0"  # fixed tag the notebooks check out
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_SCRATCH = Path("/tmp/football")  # processed data: rebuilt each session, not saved as output

# ---------------------------------------------------------------- detection and tracking (Stage 3)
# Tracker and ball settings were tuned on one SoccerNet tracking clip (SNMOT-132) against its
# ground truth, as an internal check only; they are not validated on other footage.
PEOPLE_WEIGHTS = MODELS_DIR / WEIGHTS_NAME.format(target="people")
BALL_WEIGHTS = MODELS_DIR / WEIGHTS_NAME.format(target="ball")
DETECT_IMGSZ = 1280
DETECT_CONF = 0.1  # both models run this low; ByteTrack needs the low-score boxes
# Per-class confidence for reported detections; the ball is kept lower than people.
CLASS_CONF = {"player": 0.3, "referee": 0.3, "ball": 0.10}
# One box per person: suppress overlapping player/referee boxes across classes.
PEOPLE_AGNOSTIC_NMS = True

BYTETRACK = {
    "track_high_thresh": 0.3,   # first association stage
    "track_low_thresh": 0.1,    # second stage recovers occluded, low-score boxes
    "new_track_thresh": 0.4,    # start a track only from a confident box
    "match_thresh": 0.9,
    "fuse_score": False,        # fusing scores lowered IDF1 on the tuning clip
}
TRACK_BUFFER_SECONDS = 1.0  # lost tracks kept this long; frames = round(fps * seconds)

# Hard cut when the HSV histogram Bhattacharyya distance between frames exceeds this.
SCENE_CUT_THRESHOLD = 0.5
SCENE_CUT_RESIZE = (160, 90)

# Teams
TORSO_BOX = {"x": (0.25, 0.75), "y": (0.15, 0.50)}  # fractions of the player box
PITCH_HSV_LOW = (35, 40, 40)    # OpenCV HSV (H 0-179): green grass
PITCH_HSV_HIGH = (85, 255, 255)
TEAM_MIN_PIXELS = 20            # fewer non-pitch torso pixels -> no feature for that crop
TEAM_FIT_SECONDS = 3.0          # crops sampled from the start of the video
TEAM_FIT_MIN_CROPS = 30
TEAM_FIT_MAX_CROPS = 600
TEAM_UNKNOWN_FACTOR = 2.0       # distance > factor x p90 of fit distances -> unknown
TEAM_LABELS = ("A", "B")

# Ball
BALL_MAX_GAP_SECONDS = 0.5       # estimate this long without a detection, then lost
BALL_MAX_SPEED_FRAC = 0.03       # max plausible move per frame, as a fraction of frame width
BALL_DISTANCE_WEIGHT = 0.5       # candidate score = conf - weight * dist / gate

# ---------------------------------------------------------------- video output and analytics (Stage 4)
# One fixed colour per category (team colours are labels, not the real shirt colours).
DRAW_COLORS = {"A": "#1E88E5", "B": "#E53935", "unknown": "#9E9E9E", "referee": "#FDD835", "ball": "#00E676"}
DRAW_LABEL_SCALE = 0.4
BALL_TRAIL_SECONDS = 1.0
VIDEO_NAME = "annotated.mp4"
TRACKS_CSV, BALL_CSV, SUMMARY_JSON = "tracks.csv", "ball.csv", "summary.json"
# H.264 through imageio-ffmpeg, so the MP4 plays in browsers (OpenCV's mp4v often does not).
VIDEO_CODEC = "libx264"
VIDEO_OUTPUT_PARAMS = ["-crf", "23", "-preset", "veryfast", "-movflags", "+faststart"]
SHORT_TRACK_SECONDS = 1.0

# ------------------------------------------------------------------------- dashboard (Stage 5)
SAMPLE_VIDEOS_DIR = RAW_DIR / "clips"           # videos offered as samples (gitignored)
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
METRICS_FILES = {t: REPORTS_DIR / f"results_{t}" / f"metrics_{t}.json" for t in TARGETS}
# Chart colours follow the video's categories; referee uses a darker yellow that stays
# readable on white (palette checked for lightness, chroma and colour-blind separation).
CHART_COLORS = {"A": "#1E88E5", "B": "#E53935", "unknown": "#9E9E9E", "referee": "#C9A000",
                "player": "#1E88E5", "detected": "#2E7D32", "estimated": "#81C784", "lost": "#BDBDBD"}

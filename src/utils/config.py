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

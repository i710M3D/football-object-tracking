"""Shared synthetic fixtures (no real data)."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.utils import config

W, H = 160, 90
SOURCE_NAMES = ["ball", "goalkeeper", "player", "referee"]  # deliberately not the final order
# Labels in source IDs: 0 ball, 1 goalkeeper, 2 player, 3 referee
FULL_LABEL = "2 0.3 0.5 0.1 0.3\n1 0.1 0.5 0.1 0.3\n3 0.6 0.5 0.1 0.3\n0 0.8 0.8 0.02 0.03\n"


def _noise_image(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (H, W, 3), dtype=np.uint8))


def _add(root: Path, split: str, original: str, rf: str, img: Image.Image, label: str | None) -> Path:
    ip = root / split / "images" / f"{original}_jpg.rf.{rf}.jpg"
    ip.parent.mkdir(parents=True, exist_ok=True)
    img.save(ip, format="PNG")  # lossless keeps hashes predictable; extension does not matter
    if label is not None:
        lp = root / split / "labels" / f"{ip.stem}.txt"
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(label)
    return ip


@pytest.fixture(autouse=True)
def _one_frame_blocks(monkeypatch):
    """Fixture frame numbers are consecutive; one block per frame unless a test says otherwise."""
    monkeypatch.setattr(config, "TEMPORAL_BLOCK_FRAMES", 1)


@pytest.fixture
def synthetic(tmp_path: Path) -> Path:
    """Nested dataset under an arbitrarily named folder, like /kaggle/input/<x>/<y>/."""
    root = tmp_path / "input" / "anything" / "export-v1"
    root.mkdir(parents=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"nc": 4, "names": SOURCE_NAMES,
                                                    "roboflow": {"license": "CC BY 4.0"}}))
    shipped = ["train", "valid", "test"]
    for k in range(40):
        _add(root, shipped[k % 3], f"frame_{k:04d}", f"h{k}", _noise_image(k), FULL_LABEL)
    # a few background images (no boxes at all)
    for k in range(40, 44):
        _add(root, "train", f"frame_{k:04d}", f"h{k}", _noise_image(k), "")
    # exact duplicate (same bytes, different Roboflow hash) shipped in another split
    src = root / "train" / "images" / "frame_0000_jpg.rf.h0.jpg"
    dup = root / "test" / "images" / "copy_0000_jpg.rf.dup.jpg"
    dup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dup)
    (root / "test" / "labels" / "copy_0000_jpg.rf.dup.txt").write_text(FULL_LABEL)
    # near duplicate (slightly brighter) of frame_0001 in a different split
    arr = np.asarray(_noise_image(1)).astype(np.int16) + 4
    _add(root, "test", "near_0001", "nd", Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), FULL_LABEL)
    # an image without label file and an orphan label
    _add(root, "train", "nolabel_0001", "nl", _noise_image(999), None)
    (root / "train" / "labels" / "orphan.txt").write_text("2 0.5 0.5 0.1 0.1\n")
    return tmp_path / "input"

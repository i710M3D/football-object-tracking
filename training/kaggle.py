"""Kaggle helpers called by the two thin notebooks. Every failure says which
notebook setting to fix."""
from __future__ import annotations

import shutil
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset_inspection import DatasetDiscoveryError, discover_dataset  # noqa: E402
from src.utils import config  # noqa: E402


class KaggleSetupError(RuntimeError):
    pass


def check_gpu() -> str:
    import torch

    if not torch.cuda.is_available():
        raise KaggleSetupError(
            "No GPU. In the notebook sidebar open Settings > Accelerator and choose a GPU "
            "(T4 or P100), then Run All again.")
    name = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[gpu] {name}, {mem:.1f} GB, {torch.cuda.device_count()} device(s); training uses device 0. "
          f"torch {torch.__version__}")
    return name


def check_internet(host: str = "github.com", port: int = 443, timeout: float = 5.0) -> None:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
    except OSError as e:
        raise KaggleSetupError(
            "No internet. In Settings turn Internet on (Kaggle may ask for phone verification). "
            "It is needed for pip and the pretrained yolo11n.pt.") from e


def find_dataset_root(search_root: Path = config.KAGGLE_INPUT) -> Path:
    """Locate the attached Roboflow export anywhere under /kaggle/input."""
    try:
        src = discover_dataset(search_root)
    except DatasetDiscoveryError as e:
        raise KaggleSetupError(
            f"Dataset not found: {e}\nIn the sidebar use Add Input and attach your private "
            "dataset (the unzipped Roboflow YOLO11 export).") from e
    print(f"[data] found {len(src.images)} images in {src.root} (classes: {src.names})")
    return src.root


def list_outputs(folder: Path = config.KAGGLE_WORKING) -> list[Path]:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and "runs" not in p.relative_to(folder).parts)
    for p in files:
        print(f"{p.stat().st_size / 1e6:9.2f} MB  {p.relative_to(folder)}")
    total, used, free = shutil.disk_usage(folder)
    print(f"[disk] {free / 1e9:.1f} GB free in {folder}")
    return files

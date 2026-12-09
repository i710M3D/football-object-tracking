"""Generate the two Kaggle notebooks from one template; they differ only in TARGET.

Usage:  python -m training.make_notebooks
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import config  # noqa: E402

INTRO = """# Football object tracking: train the `{target}` model

YOLO11n at imgsz 1280. All logic lives in the repository; this notebook only calls it.

**Before Run All**
1. Settings > Accelerator: a GPU (T4 or P100).
2. Settings > Internet: On (Kaggle may ask for phone verification).
3. Add Input: your private dataset with the unzipped Roboflow YOLO11 export.
4. Optional: set `SMOKE_TEST = True` first. It trains 1 epoch on a small subset to check the setup cheaply.

**Resume after a timeout:** attach the previous version's output as an input and set `RESUME_FROM`
to its `runs/{target}/weights/last.pt`.

Outputs in `/kaggle/working/`: `best_{target}_YOLO.pt`, `results_{target}/` (metrics, plots,
`data.yaml`, split manifest, dataset reports) and `results_{target}.zip`."""

PARAMS = """TARGET = "{target}"
SMOKE_TEST = False  # True: 1 epoch on a small subset, to validate everything cheaply
REPO_URL = "{repo_url}"
REPO_REF = "{repo_ref}"  # fixed tag or branch
RESUME_FROM = ""  # e.g. "/kaggle/input/<previous-output>/runs/{target}/weights/last.pt\""""

BOOTSTRAP = """# Get the code: clone at REPO_REF, or fall back to an attached copy of the repository.
import os, shutil, subprocess, sys
from pathlib import Path

REPO_DIR = Path("/tmp/repo")

def attached_source():
    for p in Path("/kaggle/input").rglob("train.py"):
        root = p.parent.parent
        if p.parent.name == "training" and (root / "src" / "data" / "preprocessing.py").exists():
            return root
    return None

if not (REPO_DIR / "training" / "train.py").exists():
    r = subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", REPO_REF, REPO_URL, str(REPO_DIR)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        src = attached_source()
        if src is None:
            raise RuntimeError(f"Could not clone {REPO_URL} at {REPO_REF}:\\n{r.stderr}\\n"
                               "Turn Internet on in Settings, check that REPO_REF exists, "
                               "or attach a copy of the repository as an input.")
        print(f"[repo] clone failed, using attached copy {src}")
        shutil.copytree(src, REPO_DIR)
os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"[repo] {REPO_DIR} at {head or 'attached copy'}")"""

INSTALL = """from training.kaggle import check_internet
check_internet()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=True)"""

GPU = """from training.kaggle import check_gpu
check_gpu()"""

DATA = """from src.utils import config
from training.kaggle import find_dataset_root

WORK, SCRATCH = config.KAGGLE_WORKING, config.KAGGLE_SCRATCH
DATA_ROOT = find_dataset_root()"""

TRAIN = """# Stage 1 data pipeline (deterministic splits, same for both targets), then training.
from training.train import run_training

weights, data_yaml = run_training(
    TARGET, search_root=DATA_ROOT, processed_dir=SCRATCH / "processed", reports_dir=SCRATCH / "reports",
    project=WORK / "runs", output_dir=WORK, smoke=SMOKE_TEST,
    resume_from=Path(RESUME_FROM) if RESUME_FROM else None, overrides={"device": 0})"""

EVALUATE = """# Validation metrics, then the test split once; plots and results zip.
from training.evaluate import run_evaluation

results = run_evaluation(TARGET, weights, data_yaml, WORK, reports_dir=SCRATCH / "reports",
                         train_run_dir=WORK / "runs" / TARGET, device=0)"""

LIST = """from training.kaggle import list_outputs
list_outputs()"""

OUTRO = """**Next:** download `best_{target}_YOLO.pt` into the repo's `models/` and unzip
`results_{target}.zip` into `outputs/reports/`. Check that both notebooks printed the same
split manifest sha256."""


def build(target: str) -> nbformat.NotebookNode:
    fmt = {"target": target, "repo_url": config.REPO_URL, "repo_ref": config.REPO_REF}
    cells = [new_markdown_cell(INTRO.format(**fmt)), new_code_cell(PARAMS.format(**fmt))]
    cells += [new_code_cell(src) for src in (BOOTSTRAP, INSTALL, GPU, DATA, TRAIN, EVALUATE, LIST)]
    cells.append(new_markdown_cell(OUTRO.format(**fmt)))
    for i, cell in enumerate(cells):
        cell.id = f"cell-{i:02d}"  # fixed ids: the notebooks differ only in their target
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main() -> None:
    out = config.PROJECT_ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for target in config.TARGETS:
        nb = build(target)
        nbformat.validate(nb)
        path = out / f"kaggle_train_{target}.ipynb"
        nbformat.write(nb, str(path))
        print(path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

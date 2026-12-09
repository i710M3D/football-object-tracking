"""Stage 2 tests: smoke subset, metrics extraction, resume checkpoint handling,
Kaggle setup errors and notebook validity. No training here (see the CPU check)."""
from __future__ import annotations

import json
import re
import socket
from pathlib import Path

import nbformat
import pytest
import yaml

from src.data import preprocessing as pp
from src.utils import config
from training import kaggle, make_notebooks
from training.evaluate import metrics_to_dict, render_markdown
from training.train import make_smoke_subset, retarget_checkpoint


def test_smoke_subset_keeps_the_same_splits(synthetic: Path, tmp_path: Path):
    out = tmp_path / "processed"
    pp.run_pipeline(synthetic, out, tmp_path / "rep", seed=7)
    full = json.loads((out / "people" / pp.MANIFEST_NAME).read_text())
    data_yaml = make_smoke_subset(out / "people", out / "people_smoke", {"train": 5, "val": 2, "test": 2})

    smoke = json.loads((out / "people_smoke" / pp.MANIFEST_NAME).read_text())
    for split, n in {"train": 5, "val": 2, "test": 2}.items():
        assert smoke["files"][split] == full["files"][split][:n]
        assert len(list((out / "people_smoke" / "images" / split).iterdir())) == n
        assert len(list((out / "people_smoke" / "labels" / split).iterdir())) == n
    data = yaml.safe_load(data_yaml.read_text())
    assert Path(data["path"]) == (out / "people_smoke").resolve()
    assert data["names"] == {0: "player", 1: "referee"}
    assert smoke["sha256"] == full["sha256"]  # identifies the full split it came from


class _FakeBox:
    mp, mr, map50, map = 0.8, 0.7, 0.75, 0.5

    def class_result(self, i):
        return [(0.9, 0.8, 0.85, 0.6), (0.6, 0.5, 0.55, 0.3)][i]


class _FakeMetrics:
    box = _FakeBox()
    ap_class_index = [0, 1]
    names = {0: "player", 1: "referee"}
    speed = {"inference": 3.14159}


def test_metrics_to_dict_per_class():
    d = metrics_to_dict(_FakeMetrics())
    assert d["per_class"]["referee"] == {"precision": 0.6, "recall": 0.5, "mAP50": 0.55, "mAP50-95": 0.3}
    assert d["all"]["mAP50-95"] == 0.5 and d["speed_ms_per_image"] == {"inference": 3.14}
    md = render_markdown("people", {"weights": "w.pt", "imgsz": 1280,
                                    "val": d | {"images": 10}, "test": d | {"images": 9}})
    assert "| referee | 0.600 | 0.500 | 0.550 | 0.300 |" in md and "## test (9 images)" in md


def test_retarget_checkpoint(tmp_path: Path):
    torch = pytest.importorskip("torch")
    ck = tmp_path / "old" / "people" / "weights" / "last.pt"
    ck.parent.mkdir(parents=True)
    torch.save({"epoch": 3, "train_args": {"save_dir": "/kaggle/working/runs/people", "data": "/gone.yaml"}}, ck)
    run_dir = tmp_path / "new" / "people"
    retarget_checkpoint(ck, run_dir, tmp_path / "data.yaml")
    args = torch.load(ck, weights_only=False)["train_args"]
    assert args["save_dir"] == str(run_dir) and args["name"] == "people"
    assert args["data"] == str((tmp_path / "data.yaml").resolve())

    torch.save({"epoch": -1, "train_args": {"save_dir": "x"}}, ck)  # finished run
    with pytest.raises(ValueError, match="nothing to resume"):
        retarget_checkpoint(ck, run_dir, tmp_path / "data.yaml")


def test_kaggle_errors_name_the_setting(tmp_path: Path, monkeypatch):
    with pytest.raises(kaggle.KaggleSetupError, match="Add Input"):
        kaggle.find_dataset_root(tmp_path)

    def no_network(*a, **k):
        raise OSError("unreachable")
    monkeypatch.setattr(socket, "create_connection", no_network)
    with pytest.raises(kaggle.KaggleSetupError, match="Internet on"):
        kaggle.check_internet()


def test_kaggle_finds_nested_dataset(synthetic: Path):
    root = kaggle.find_dataset_root(synthetic)
    assert root.name == "export-v1"


def test_notebooks_valid_current_and_identical_except_target():
    texts = {}
    for target in config.TARGETS:
        path = config.PROJECT_ROOT / "notebooks" / f"kaggle_train_{target}.ipynb"
        nb = nbformat.read(str(path), as_version=4)
        nbformat.validate(nb)
        assert nb == make_notebooks.build(target), f"{path.name} is stale: run python -m training.make_notebooks"
        assert f'TARGET = "{target}"' in nb.cells[1].source
        assert "SMOKE_TEST = False" in nb.cells[1].source
        for cell in nb.cells:
            if cell.cell_type == "code":
                compile(cell.source, path.name, "exec")
        # every occurrence of the target is a whole token: `x`, "x", _x_, /x/, results_x
        texts[target] = re.sub(rf"(?<![A-Za-z]){target}", "<T>", "\n".join(c.source for c in nb.cells))
    assert texts["ball"] == texts["people"]

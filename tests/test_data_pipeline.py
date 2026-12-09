"""Stage 1 tests on small synthetic fixtures (no real data)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.data import preprocessing as pp
from src.data.dataset_inspection import discover_dataset, load_records, parse_label_text
from src.utils import config

from tests.conftest import SOURCE_NAMES, _add, _noise_image


# ------------------------------------------------------------------ mapping
def test_class_map_by_name_not_id():
    m = pp.build_class_map({0: "Ball", 1: "goalkeeper", 2: "player", 3: "referee"})
    assert m == {0: 2, 1: 0, 2: 0, 3: 1}


def test_unknown_class_name_raises():
    with pytest.raises(pp.UnknownClassError):
        pp.build_class_map({0: "player", 1: "coach"})


# ------------------------------------------------------------------ invalid labels
def test_parse_labels_polygon_clip_and_drops():
    text = "\n".join([
        "0 0.5 0.5 0.2 0.2",                 # ok
        "1 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4",  # polygon -> box (0.1..0.3, 0.1..0.4)
        "2 0.995 0.5 0.02 0.1",              # slightly outside -> clipped
        "2 0.5 0.5 1.5 0.1",                 # far outside -> dropped
        "2 0.5 0.5 0.0 0.1",                 # zero area -> dropped
        "2 0.5 0.5",                         # malformed token count
        "x 0.5 0.5 0.1 0.1",                 # malformed class
        "9 0.5 0.5 0.1 0.1",                 # class id not in names
    ])
    boxes, issues = parse_label_text(text, 1000, 1000, num_classes=4)
    assert len(boxes) == 3
    cls, xc, yc, w, h = boxes[1]
    assert cls == 1 and xc == pytest.approx(0.2) and yc == pytest.approx(0.25)
    assert w == pytest.approx(0.2) and h == pytest.approx(0.3)
    _, xc, _, w, _ = boxes[2]
    assert xc + w / 2 == pytest.approx(1.0)
    assert issues == {"polygon_converted": 1, "clipped": 1, "out_of_bounds": 1,
                      "zero_area": 1, "malformed": 2, "unknown_class_id": 1}


# ------------------------------------------------------------------ discovery
def test_discovery_finds_nested_dataset_by_content(synthetic: Path):
    src = discover_dataset(synthetic)
    assert src.names == dict(enumerate(SOURCE_NAMES))
    assert len(src.images) == 47
    assert sum(1 for _, lbl, _ in src.images if lbl is None) == 1
    assert [p.name for p in src.orphan_labels] == ["orphan.txt"]
    assert src.meta["license"] == "CC BY 4.0"


def test_discovery_rejects_two_datasets(synthetic: Path, tmp_path: Path):
    other = synthetic / "second"
    other.mkdir()
    (other / "data.yaml").write_text("names: [player]\n")
    assert discover_dataset(synthetic).yaml_path.parent.name == "export-v1"  # no images: ignored
    _add(other, "train", "x", "a", _noise_image(5), "0 0.5 0.5 0.1 0.1\n")
    with pytest.raises(RuntimeError, match="exactly one dataset"):
        discover_dataset(synthetic)


# ------------------------------------------------------------------ duplicates
def test_exact_and_near_duplicates(synthetic: Path):
    recs = [r for r in load_records(discover_dataset(synthetic)) if r.label is not None]
    kept, dropped = pp.find_exact_duplicates(recs)
    assert len(dropped) == 1 and len(kept) == len(recs) - 1
    pairs = pp.near_duplicate_pairs(kept)
    names = {frozenset((kept[i].original_name, kept[j].original_name)) for i, j, _ in pairs}
    assert names == {frozenset(("frame_0001_jpg", "near_0001_jpg"))}


# ------------------------------------------------------------------ full pipeline
def test_pipeline_no_group_across_splits(synthetic: Path, tmp_path: Path):
    out, rep_dir = tmp_path / "processed", tmp_path / "reports"
    rep = pp.run_pipeline(synthetic, out, rep_dir, seed=7)

    # identical images and splits for both targets
    for split in ("train", "val", "test"):
        people = sorted(p.name for p in (out / "people" / "images" / split).iterdir())
        ball = sorted(p.name for p in (out / "ball" / "images" / split).iterdir())
        assert people == ball and people

    # every split holds every class
    for split, st in rep["splits"]["stats"].items():
        assert all(v > 0 for v in st["instances_per_class"].values()), split

    # near-duplicate pair landed in the same split; exact duplicate dropped; unlabeled excluded
    where = {p.name: s for s in ("train", "val", "test") for p in (out / "people" / "images" / s).iterdir()}
    assert where["frame_0001_jpg.rf.h1.jpg"] == where["near_0001_jpg.rf.nd.jpg"]
    assert ("copy_0000_jpg.rf.dup.jpg" in where) != ("frame_0000_jpg.rf.h0.jpg" in where)
    assert "nolabel_0001_jpg.rf.nl.jpg" not in where
    assert len(where) == 45

    # class remapping per target
    lbl = (out / "people" / "labels" / where["frame_0002_jpg.rf.h2.jpg"] / "frame_0002_jpg.rf.h2.txt").read_text()
    assert sorted(l.split()[0] for l in lbl.splitlines()) == ["0", "0", "1"]  # player, goalkeeper->player, referee
    lbl = (out / "ball" / "labels" / where["frame_0002_jpg.rf.h2.jpg"] / "frame_0002_jpg.rf.h2.txt").read_text()
    assert [l.split()[0] for l in lbl.splitlines()] == ["0"]
    bg = out / "ball" / "labels" / where["frame_0040_jpg.rf.h40.jpg"] / "frame_0040_jpg.rf.h40.txt"
    assert bg.exists() and bg.read_text() == ""

    data = yaml.safe_load((out / "people" / "data.yaml").read_text())
    assert data["names"] == {0: "player", 1: "referee"}
    assert yaml.safe_load((out / "ball" / "data.yaml").read_text())["names"] == {0: "ball"}
    assert rep["ball_background"]["images_without_ball"] == 4
    assert (rep_dir / "dataset_report.md").exists() and (rep_dir / "ball_background_samples.jpg").exists()


def test_temporal_blocks_stay_in_one_split(synthetic: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "TEMPORAL_BLOCK_FRAMES", 10)
    out = tmp_path / "processed"
    rep = pp.run_pipeline(synthetic, out, tmp_path / "rep", seed=5)
    where = {p.name: s for s in ("train", "val", "test") for p in (out / "people" / "images" / s).iterdir()}
    for block in range(4):
        splits = {s for n, s in where.items() if n.startswith("frame_") and int(n[6:10]) // 10 == block}
        assert len(splits) == 1, block
    assert rep["provenance"]["images_with_frame_number"] == 43  # frame_0000 lost to its exact duplicate


def test_pipeline_is_deterministic(synthetic: Path, tmp_path: Path):
    a = pp.run_pipeline(synthetic, tmp_path / "a", tmp_path / "ra", seed=3)
    b = pp.run_pipeline(synthetic, tmp_path / "b", tmp_path / "rb", seed=3)
    assert a["splits"]["manifest_sha256"] == b["splits"]["manifest_sha256"]


def test_split_keeps_groups_whole_and_augmented_in_train():
    recs = []
    for k in range(30):
        r = type("R", (), {})()
        r.boxes = [(0, .5, .5, .1, .1), (1, .5, .5, .1, .1), (2, .5, .5, .1, .1)]
        r.image = Path(f"img_{k:02d}.jpg")
        recs.append(r)
    groups = [[0, 1, 2], [3, 4], [5, 6, 7, 8]] + [[k] for k in range(9, 30)]
    splits, _ = pp.split_groups(recs, groups, seed=1, forced_train={2})
    owner = {i: s for s, idx in splits.items() for i in idx}
    for g in groups:
        assert len({owner[i] for i in g}) == 1
    assert owner[5] == "train"


def test_missing_class_names_asks_user(tmp_path: Path):
    root = tmp_path / "noyaml"
    _add(root, "train", "f1", "a", _noise_image(1), "0 0.5 0.5 0.2 0.2\n")
    with pytest.raises(pp.MissingClassNamesError):
        pp.run_pipeline(root, tmp_path / "out", tmp_path / "rep")
    assert (tmp_path / "rep" / "class_id_contact_sheet.jpg").exists()


def test_refuses_to_delete_foreign_output(synthetic: Path, tmp_path: Path):
    out = tmp_path / "processed"
    (out / "people").mkdir(parents=True)
    (out / "people" / "keep.txt").write_text("user file")
    with pytest.raises(FileExistsError):
        pp.run_pipeline(synthetic, out, tmp_path / "rep")

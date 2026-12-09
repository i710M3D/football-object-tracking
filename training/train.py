"""Train one specialised YOLO11n model: ``people`` (player, referee) or ``ball``.

Runs the Stage 1 data pipeline first (deterministic, so both targets get the same
splits), then trains from the pretrained weights. Supports a 1-epoch smoke test on a
small subset and resuming from a checkpoint (Kaggle sessions are time-limited).

Usage:
    python -m training.train --target people
    python -m training.train --target ball --smoke --device cpu --imgsz 320
    python -m training.train --target people --resume-from path/to/last.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocessing import MANIFEST_NAME, safe_clear, run_pipeline  # noqa: E402
from src.utils import config  # noqa: E402
from src.utils.helpers import link_or_copy, write_json  # noqa: E402


def prepare_data(target: str, search_root: Path, processed_dir: Path, reports_dir: Path,
                 smoke: bool = False) -> Path:
    """Build both datasets from the raw export and return this target's data.yaml."""
    report = run_pipeline(search_root, processed_dir, reports_dir)
    print(f"[data] splits {json.dumps({s: v['images'] for s, v in report['splits']['stats'].items()})}, "
          f"manifest sha256 {report['splits']['manifest_sha256']}")
    data_yaml = processed_dir / target / "data.yaml"
    if smoke:
        data_yaml = make_smoke_subset(processed_dir / target, processed_dir / f"{target}_smoke")
        print(f"[data] SMOKE_TEST subset: {data_yaml}")
    return data_yaml


def make_smoke_subset(src_dir: Path, dst_dir: Path, counts: dict[str, int] | None = None) -> Path:
    """First N images of each split (from the split manifest): same splits, tiny size."""
    counts = counts or config.SMOKE_IMAGES
    manifest = json.loads((src_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    safe_clear(dst_dir)
    files = {}
    for split, n in counts.items():
        files[split] = manifest["files"][split][:n]
        for name in files[split]:
            stem = Path(name).stem
            link_or_copy(src_dir / "images" / split / name, dst_dir / "images" / split / name)
            link_or_copy(src_dir / "labels" / split / f"{stem}.txt", dst_dir / "labels" / split / f"{stem}.txt")
    data = yaml.safe_load((src_dir / "data.yaml").read_text(encoding="utf-8"))
    data["path"] = dst_dir.resolve().as_posix()
    (dst_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    write_json(dst_dir / MANIFEST_NAME, {**manifest, "smoke": True, "files": files,
                                         "counts": {s: len(v) for s, v in files.items()}})
    return dst_dir / "data.yaml"


def retarget_checkpoint(ckpt_path: Path, run_dir: Path, data_yaml: Path) -> None:
    """A checkpoint stores the run folder and data.yaml of the session that wrote it.
    Point both at this session's paths so the resumed run writes next to the checkpoint."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt.get("train_args") or {}
    if not args or ckpt.get("epoch", -1) < 0:
        raise ValueError(f"{ckpt_path} is a finished or stripped checkpoint; nothing to resume.")
    args.update(save_dir=str(run_dir), project=str(run_dir.parent), name=run_dir.name,
                data=str(Path(data_yaml).resolve()))
    torch.save(ckpt, ckpt_path)


def train(target: str, data_yaml: Path, project: Path, overrides: dict | None = None,
          resume_from: Path | None = None) -> Path:
    """Train (or resume) and return the run's best.pt."""
    project = Path(project).resolve()  # Ultralytics puts relative projects under runs/detect
    from ultralytics import YOLO

    if resume_from:
        resume_from = Path(resume_from)
        if not resume_from.exists():
            raise FileNotFoundError(f"Checkpoint to resume from not found: {resume_from}")
        run_dir = project / target
        if run_dir.resolve() not in resume_from.resolve().parents:
            # Checkpoint from an attached (read-only) previous output: copy its run folder
            # (best.pt, results.csv ...) so the resumed run continues in the same place.
            if run_dir.exists():
                raise FileExistsError(f"{run_dir} already exists; remove it or resume from its own last.pt")
            shutil.copytree(resume_from.parents[1], run_dir)
            resume_from = run_dir / "weights" / resume_from.name
        retarget_checkpoint(resume_from, run_dir, data_yaml)
        print(f"[train] resuming from {resume_from}")
        model = YOLO(str(resume_from))
        model.train(resume=True)
    else:
        args = {**config.TRAIN_ARGS, **(overrides or {})}
        print(f"[train] {target}: {json.dumps(args)}")
        model = YOLO(config.PRETRAINED_WEIGHTS)
        model.train(data=str(data_yaml), project=str(project), name=target, exist_ok=True, **args)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished without {best}")
    return best


def export_weights(best: Path, target: str, output_dir: Path) -> Path:
    dst = output_dir / config.WEIGHTS_NAME.format(target=target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    print(f"[export] {dst}")
    return dst


def run_training(target: str, search_root: Path = config.RAW_DIR, processed_dir: Path = config.PROCESSED_DIR,
                 reports_dir: Path = config.REPORTS_DIR, project: Path = config.TRAINING_DIR,
                 output_dir: Path = config.TRAINING_DIR, smoke: bool = False,
                 resume_from: Path | None = None, overrides: dict | None = None) -> tuple[Path, Path]:
    """Data pipeline -> train -> exported weights. Returns (weights, data.yaml)."""
    if target not in config.TARGETS:
        raise ValueError(f"--target must be one of {list(config.TARGETS)}")
    data_yaml = prepare_data(target, search_root, processed_dir, reports_dir, smoke)
    overrides = dict(overrides or {})
    if smoke:
        overrides.setdefault("epochs", config.SMOKE_EPOCHS)
    best = train(target, data_yaml, project, overrides, resume_from)
    return export_weights(best, target, output_dir), data_yaml


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the people or ball YOLO11n model.")
    ap.add_argument("--target", required=True, choices=list(config.TARGETS))
    ap.add_argument("--data-root", type=Path, default=config.RAW_DIR, help="folder to search for the raw dataset")
    ap.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    ap.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    ap.add_argument("--project", type=Path, default=config.TRAINING_DIR, help="Ultralytics run folder")
    ap.add_argument("--output-dir", type=Path, default=config.TRAINING_DIR, help="where best_<target>_YOLO.pt goes")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a small subset")
    ap.add_argument("--resume-from", type=Path, help="last.pt of an interrupted run")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=float, help="-1 = AutoBatch; a fraction = share of GPU memory")
    ap.add_argument("--device", help="e.g. 0 or cpu (default: Ultralytics picks)")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args(argv)
    overrides = {k: v for k, v in {"epochs": a.epochs, "imgsz": a.imgsz, "device": a.device,
                                   "workers": a.workers}.items() if v is not None}
    if a.batch is not None:
        overrides["batch"] = int(a.batch) if a.batch >= 1 or a.batch == -1 else a.batch
    run_training(a.target, a.data_root, a.processed_dir, a.reports_dir, a.project, a.output_dir,
                 a.smoke, a.resume_from, overrides)


if __name__ == "__main__":
    main()

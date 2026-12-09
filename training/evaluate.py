"""Evaluate a trained model on validation (used for model selection) and, once,
on the test split; save per-class metrics, plots and a results zip.

Usage:
    python -m training.evaluate --target people --weights path/best_people_YOLO.pt \
        --data data/processed/people/data.yaml [--zip]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocessing import MANIFEST_NAME  # noqa: E402
from src.utils import config  # noqa: E402
from src.utils.helpers import write_json  # noqa: E402

PLOT_PATTERNS = ("confusion_matrix*.png", "*PR_curve*.png", "*P_curve*.png", "*R_curve*.png", "*F1_curve*.png")
TRAINING_FILES = ("results.csv", "results.png", "args.yaml", "labels.jpg")


def metrics_to_dict(metrics) -> dict:
    """Overall and per-class precision, recall, mAP@50 and mAP@50-95."""
    box = metrics.box
    per_class = {}
    for i, cls in enumerate(metrics.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class[metrics.names[int(cls)]] = {
            "precision": round(float(p), 4), "recall": round(float(r), 4),
            "mAP50": round(float(ap50), 4), "mAP50-95": round(float(ap), 4),
        }
    return {
        "all": {"precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
                "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4)},
        "per_class": per_class,
        "speed_ms_per_image": {k: round(float(v), 2) for k, v in (metrics.speed or {}).items()},
    }


def render_markdown(target: str, results: dict) -> str:
    lines = [f"# Metrics: {target} model", "",
             f"Weights `{results['weights']}`, imgsz {results['imgsz']}. Validation selected the "
             "checkpoint; the test split was evaluated once.", ""]
    for split in ("val", "test"):
        res = results[split]
        lines += [f"## {split} ({res['images']} images)", "",
                  "| Class | Precision | Recall | mAP@50 | mAP@50-95 |", "|---|---|---|---|---|"]
        for name, m in {**res["per_class"], "all": res["all"]}.items():
            lines.append(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['mAP50']:.3f} | {m['mAP50-95']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def _count_images(data_yaml: Path, split: str) -> int:
    import yaml
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    folder = Path(data["path"]) / data[split]
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in config.IMAGE_EXTENSIONS)


def evaluate(target: str, weights: Path, data_yaml: Path, results_dir: Path,
             imgsz: int | None = None, device: str | None = None, batch: int = 8) -> dict:
    from ultralytics import YOLO

    imgsz = imgsz or config.TRAIN_ARGS["imgsz"]
    model = YOLO(str(weights))
    results = {"target": target, "weights": weights.name, "imgsz": imgsz}
    for split in ("val", "test"):
        m = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device,
                      plots=True, project=str((results_dir / "eval_runs").resolve()), name=split, exist_ok=True)
        results[split] = metrics_to_dict(m) | {"images": _count_images(data_yaml, split)}
        plots = results_dir / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        for pattern in PLOT_PATTERNS:
            for f in Path(m.save_dir).glob(pattern):
                shutil.copy2(f, plots / f"{split}_{f.name}")
    write_json(results_dir / f"metrics_{target}.json", results)
    (results_dir / f"metrics_{target}.md").write_text(render_markdown(target, results), encoding="utf-8")
    print(render_markdown(target, results))
    return results


def collect_artifacts(target: str, results_dir: Path, data_yaml: Path, reports_dir: Path,
                      train_run_dir: Path | None = None) -> None:
    """Copy data.yaml, split manifest, dataset reports and training plots next to the metrics."""
    shutil.copy2(data_yaml, results_dir / "data.yaml")
    manifest = data_yaml.parent / MANIFEST_NAME
    if manifest.exists():
        shutil.copy2(manifest, results_dir / MANIFEST_NAME)
    if reports_dir.exists():
        dst = results_dir / "dataset_reports"
        dst.mkdir(parents=True, exist_ok=True)
        for f in reports_dir.glob("*"):
            if f.is_file() and f.suffix in (".json", ".md", ".jpg"):
                shutil.copy2(f, dst / f.name)
    if train_run_dir and train_run_dir.exists():
        dst = results_dir / "training"
        dst.mkdir(parents=True, exist_ok=True)
        for name in TRAINING_FILES:
            if (train_run_dir / name).exists():
                shutil.copy2(train_run_dir / name, dst / name)
        for f in train_run_dir.glob("*.png"):
            shutil.copy2(f, dst / f.name)


def make_zip(target: str, output_dir: Path, results_dir: Path, weights: Path) -> Path:
    zpath = output_dir / f"results_{target}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(weights, weights.name)
        for f in sorted(results_dir.rglob("*")):
            if f.is_file() and "eval_runs" not in f.parts:
                z.write(f, Path(results_dir.name) / f.relative_to(results_dir))
    print(f"[export] {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    return zpath


def run_evaluation(target: str, weights: Path, data_yaml: Path, output_dir: Path,
                   reports_dir: Path = config.REPORTS_DIR, train_run_dir: Path | None = None,
                   imgsz: int | None = None, device: str | None = None, zip_results: bool = True) -> dict:
    results_dir = output_dir / f"results_{target}"
    results_dir.mkdir(parents=True, exist_ok=True)
    results = evaluate(target, weights, data_yaml, results_dir, imgsz, device)
    collect_artifacts(target, results_dir, data_yaml, reports_dir, train_run_dir)
    if zip_results:
        make_zip(target, output_dir, results_dir, weights)
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate a people or ball model on val and test.")
    ap.add_argument("--target", required=True, choices=list(config.TARGETS))
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="the target's data.yaml")
    ap.add_argument("--output-dir", type=Path, default=config.TRAINING_DIR)
    ap.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    ap.add_argument("--train-run-dir", type=Path, help="Ultralytics run folder, for training plots")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--device")
    ap.add_argument("--zip", action="store_true", help="also write results_<target>.zip")
    a = ap.parse_args(argv)
    run_evaluation(a.target, a.weights, a.data, a.output_dir, a.reports_dir, a.train_run_dir,
                   a.imgsz, a.device, a.zip)


if __name__ == "__main__":
    main()

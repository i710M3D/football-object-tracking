"""Clean, map, group and split the raw dataset, then write the ``people`` and
``ball`` YOLO datasets (identical images and splits) plus a dataset report.

Usage:  python -m src.data.preprocessing [--root data/raw] [--out data/processed]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from src.data.dataset_inspection import (
    DatasetSource, ImageRecord, compute_stats, discover_dataset, load_records,
    save_class_contact_sheet,
)
from src.utils import config
from src.utils.helpers import UnionFind, link_or_copy, write_json

MANIFEST_NAME = "split_manifest.json"
FINAL_NAME_TO_ID = {v: k for k, v in config.FINAL_CLASSES.items()}


class UnknownClassError(ValueError):
    pass


class MissingClassNamesError(RuntimeError):
    pass


class SplitError(RuntimeError):
    pass


# ------------------------------------------------------------------ class mapping
def build_class_map(source_names: dict[int, str]) -> dict[int, int]:
    """Source class ID -> final class ID, decided by *name* only."""
    mapping = {}
    unknown = []
    for src_id, name in source_names.items():
        final = config.CLASS_NAME_ALIASES.get(name.strip().lower())
        if final is None:
            unknown.append(name)
        else:
            mapping[src_id] = FINAL_NAME_TO_ID[final]
    if unknown:
        raise UnknownClassError(
            f"Unknown class name(s) {unknown}; add them to CLASS_NAME_ALIASES in src/utils/config.py "
            f"only if you are sure what they are."
        )
    return mapping


def remap_records(records: list[ImageRecord], class_map: dict[int, int]) -> None:
    for r in records:
        r.boxes = [(class_map[c], x, y, w, h) for c, x, y, w, h in r.boxes]


# ------------------------------------------------------------------ duplicates
def find_exact_duplicates(records: list[ImageRecord]) -> tuple[list[ImageRecord], list[dict]]:
    """Keep the first file (sorted by path) of every identical-bytes set."""
    seen: dict[str, ImageRecord] = {}
    kept, dropped = [], []
    for r in sorted(records, key=lambda r: str(r.image)):
        if r.sha256 in seen:
            first = seen[r.sha256]
            dropped.append({
                "dropped": r.image.name, "kept": first.image.name,
                "labels_differ": sorted(r.boxes) != sorted(first.boxes),
            })
        else:
            seen[r.sha256] = r
            kept.append(r)
    return kept, dropped


def near_duplicate_pairs(records: list[ImageRecord], max_hamming: int | None = None) -> list[tuple[int, int, int]]:
    """Pairs (i, j, distance) whose perceptual hashes differ by <= max_hamming bits."""
    max_hamming = config.NEAR_DUP_MAX_HAMMING if max_hamming is None else max_hamming
    if not records:
        return []
    packed = np.packbits(np.stack([r.dhash for r in records]).astype(bool), axis=1)
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
    pairs = []
    for i in range(len(records) - 1):
        dist = popcount[np.bitwise_xor(packed[i + 1:], packed[i])].sum(axis=1)
        for j in np.nonzero(dist <= max_hamming)[0]:
            pairs.append((i, i + 1 + int(j), int(dist[j])))
    return pairs


# ------------------------------------------------------------------ grouping
def match_id(rec: ImageRecord) -> str | None:
    if not config.MATCH_ID_REGEX:
        return None
    m = re.search(config.MATCH_ID_REGEX, rec.original_name)
    return m.group("match") if m else None


def temporal_block(rec: ImageRecord) -> int | None:
    if not config.FRAME_NUMBER_REGEX:
        return None
    m = re.search(config.FRAME_NUMBER_REGEX, rec.original_name)
    return int(m.group("frame")) // config.TEMPORAL_BLOCK_FRAMES if m else None


def build_groups(records: list[ImageRecord], near_pairs: list[tuple[int, int, int]]) -> tuple[list[list[int]], dict]:
    """Union images that share a match id, a Roboflow original name, or a
    near-duplicate cluster. Returns groups of record indices and provenance info."""
    uf = UnionFind(len(records))
    by_key: dict[tuple[str, str], int] = {}
    match_found = frame_found = 0
    for i, r in enumerate(records):
        keys = [("orig", r.original_name)]
        mid = match_id(r)
        if mid is not None:
            keys.append(("match", mid))
            match_found += 1
        block = temporal_block(r)
        if block is not None:
            keys.append(("block", f"{mid}|{block}"))
            frame_found += 1
        for key in keys:
            if key in by_key:
                uf.union(by_key[key], i)
            else:
                by_key[key] = i
    for i, j, _ in near_pairs:
        uf.union(i, j)
    groups = sorted(uf.groups().values(), key=lambda g: records[g[0]].image.name)
    info = {
        "match_id_regex": config.MATCH_ID_REGEX,
        "images_with_match_id": match_found,
        "images_without_match_id": len(records) - match_found,
        "frame_number_regex": config.FRAME_NUMBER_REGEX,
        "temporal_block_frames": config.TEMPORAL_BLOCK_FRAMES,
        "images_with_frame_number": frame_found,
        "roboflow_original_name_found": sum(config.ROBOFLOW_SEPARATOR in r.image.name for r in records),
        "near_duplicate_pairs": len(near_pairs),
        "groups": len(groups),
        "group_size_distribution": dict(sorted(Counter(len(g) for g in groups).items())),
        "largest_group": max((len(g) for g in groups), default=0),
    }
    return groups, info


def augmented_names(records: list[ImageRecord]) -> set[str]:
    """Original names exported more than once are augmented copies (Roboflow
    writes one file per augmentation). Their groups are kept out of val/test."""
    counts = Counter(r.original_name for r in records)
    return {n for n, c in counts.items() if c > 1}


# ------------------------------------------------------------------ splitting
def _classes_in(records: list[ImageRecord], idx: list[int]) -> set[int]:
    return {b[0] for i in idx for b in records[i].boxes}


def split_groups(records: list[ImageRecord], groups: list[list[int]], seed: int = config.SEED,
                 ratios: dict[str, float] | None = None, forced_train: set[int] | None = None) -> tuple[dict[str, list[int]], int]:
    """Assign whole groups to splits so image counts approach ``ratios``. Retries
    with seed+k until every split contains every final class. Deterministic."""
    ratios = ratios or config.SPLIT_RATIOS
    forced_train = forced_train or set()
    n = sum(len(g) for g in groups)
    needed = set(config.FINAL_CLASSES)
    for attempt in range(config.SPLIT_MAX_ATTEMPTS):
        rng = random.Random(seed + attempt)
        order = list(range(len(groups)))
        rng.shuffle(order)
        order.sort(key=lambda g: -len(groups[g]))  # stable: large groups first, ties shuffled
        assigned = {s: [] for s in ratios}
        for g in order:
            if g in forced_train:
                split = "train"
            else:
                split = max(ratios, key=lambda s: ratios[s] * n - len(assigned[s]))
            assigned[split].extend(groups[g])
        if all(needed <= _classes_in(records, idx) for idx in assigned.values()):
            return {s: sorted(idx, key=lambda i: records[i].image.name) for s, idx in assigned.items()}, seed + attempt
    raise SplitError(f"No split with every class in every split after {config.SPLIT_MAX_ATTEMPTS} attempts")


def split_manifest(records: list[ImageRecord], splits: dict[str, list[int]], seed_used: int) -> dict:
    files = {s: [records[i].image.name for i in idx] for s, idx in splits.items()}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"seed": seed_used, "counts": {s: len(v) for s, v in files.items()}, "sha256": digest, "files": files}


# ------------------------------------------------------------------ writing
def safe_clear(target_dir: Path) -> None:
    """Remove a previous output of this pipeline; refuse to delete anything else."""
    if target_dir.exists():
        if not (target_dir / MANIFEST_NAME).exists():
            raise FileExistsError(f"{target_dir} exists and was not written by this pipeline; remove it yourself.")
        shutil.rmtree(target_dir)


def write_target(records: list[ImageRecord], splits: dict[str, list[int]], target: str,
                 out_dir: Path, manifest: dict) -> Path:
    classes = config.TARGETS[target]  # final name -> target id
    id_map = {FINAL_NAME_TO_ID[name]: tid for name, tid in classes.items()}
    tdir = out_dir / target
    safe_clear(tdir)
    for split, idx in splits.items():
        for i in idx:
            r = records[i]
            link_or_copy(r.image, tdir / "images" / split / r.image.name)
            lines = [f"{id_map[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                     for c, x, y, w, h in r.boxes if c in id_map]
            lbl = tdir / "labels" / split / f"{r.image.stem}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    data_yaml = {
        "path": tdir.resolve().as_posix(),  # generated per machine; not committed
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {tid: name for name, tid in classes.items()},
    }
    (tdir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    write_json(tdir / MANIFEST_NAME, manifest)
    return tdir / "data.yaml"


def save_sample_sheet(records: list[ImageRecord], out_path: Path, n: int, seed: int, title: str) -> Path | None:
    if not records:
        return None
    sample = random.Random(seed).sample(records, min(n, len(records)))
    cols, tw, th = 6, 320, 180
    rows = (len(sample) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th + 24), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), title, fill="black")
    for k, r in enumerate(sorted(sample, key=lambda r: r.image.name)):
        with Image.open(r.image) as im:
            thumb = im.convert("RGB")
            thumb.thumbnail((tw, th))
        x, y = (k % cols) * tw, 24 + (k // cols) * th
        sheet.paste(thumb, (x, y))
        draw.text((x + 3, y + 3), r.original_name[:40], fill="yellow")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=85)
    return out_path


# ------------------------------------------------------------------ pipeline
def run_pipeline(search_root: Path = config.RAW_DIR, out_dir: Path = config.PROCESSED_DIR,
                 reports_dir: Path = config.REPORTS_DIR, seed: int = config.SEED) -> dict:
    source: DatasetSource = discover_dataset(search_root)
    records = load_records(source)
    final_names = dict(config.FINAL_CLASSES)

    if not source.names:
        sheet = save_class_contact_sheet(records, reports_dir / "class_id_contact_sheet.jpg")
        raise MissingClassNamesError(
            f"The export has no class names. Look at {sheet} and say which name each ID has.")
    class_map = build_class_map(source.names)

    # Raw label issues, before any filtering.
    issues = Counter()
    for r in records:
        issues.update(r.issues)
    unreadable = [r for r in records if not r.readable]
    missing = [r for r in records if r.readable and r.label is None]
    usable = [r for r in records if r.readable and r.label is not None]
    remap_records(usable, class_map)

    kept, exact_dups = find_exact_duplicates(usable)
    near_pairs = near_duplicate_pairs(kept)
    cross_split_near = sum(1 for i, j, _ in near_pairs if kept[i].orig_split != kept[j].orig_split)
    groups, provenance = build_groups(kept, near_pairs)
    aug = augmented_names(kept)
    forced = {g for g, idx in enumerate(groups) if any(kept[i].original_name in aug for i in idx)}
    splits, seed_used = split_groups(kept, groups, seed=seed, forced_train=forced)
    manifest = split_manifest(kept, splits, seed_used)

    yamls = {t: write_target(kept, splits, t, out_dir, manifest) for t in config.TARGETS}
    write_json(out_dir / MANIFEST_NAME, manifest)

    no_ball = [r for r in kept if not any(b[0] == FINAL_NAME_TO_ID["ball"] for b in r.boxes)]
    sheet = save_sample_sheet(no_ball, reports_dir / "ball_background_samples.jpg",
                              config.BALL_BACKGROUND_SAMPLES, seed,
                              f"Images with no labelled ball ({len(no_ball)} total), random sample")

    meta = source.meta
    report = {
        "source": {
            "dataset_root": source.root.name,
            "yaml": source.yaml_path.name if source.yaml_path else None,
            "source_class_names": source.names,
            "class_map_by_name": {source.names[s]: final_names[f] for s, f in class_map.items()},
            "license": meta.get("license", "not found in export"),
            "url": meta.get("url", "not found in export"),
            "workspace": meta.get("workspace"), "project": meta.get("project"),
            "version": meta.get("version"), "title": meta.get("readme_title"),
        },
        "raw": {
            "images": len(records),
            "images_per_original_split": dict(Counter(r.orig_split for r in records)),
            "unreadable_images": [r.image.name for r in unreadable],
            "images_missing_label_file": [r.image.name for r in missing],
            "orphan_label_files": [p.name for p in source.orphan_labels],
            "label_issues": dict(issues),
            "stats": compute_stats(usable, final_names),
        },
        "duplicates": {
            "exact_dropped": exact_dups,
            "near_duplicate_pairs": len(near_pairs),
            "near_duplicate_pairs_across_original_splits": cross_split_near,
            "near_dup_hash": f"dHash {config.HASH_SIZE}x{config.HASH_SIZE}, <= {config.NEAR_DUP_MAX_HAMMING} bits",
        },
        "provenance": provenance | {
            "augmented_original_names": len(aug),
            "groups_forced_to_train": len(forced),
            "unidentified": (
                "Match/video of origin cannot be read from filenames"
                if provenance["images_with_match_id"] == 0 else None),
        },
        "splits": {
            "seed_requested": seed, "seed_used": seed_used,
            "manifest_sha256": manifest["sha256"],
            "stats": {s: compute_stats([kept[i] for i in idx], final_names) for s, idx in splits.items()},
        },
        "ball_background": {
            "images_without_ball": len(no_ball),
            "share": round(len(no_ball) / max(len(kept), 1), 4),
            "sample_sheet": sheet.name if sheet else None,
        },
        "outputs": {t: str(p.relative_to(out_dir.parent)) if p.is_relative_to(out_dir.parent) else p.name
                    for t, p in yamls.items()},
    }
    write_json(reports_dir / "dataset_report.json", report)
    (reports_dir / "dataset_report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(rep: dict) -> str:
    src, raw, dup, prov, spl = rep["source"], rep["raw"], rep["duplicates"], rep["provenance"], rep["splits"]
    st = raw["stats"]
    lines = [
        "# Dataset report", "",
        "## Source and license",
        f"- {src['title'] or src['dataset_root']}",
        f"- Roboflow workspace `{src['workspace']}`, project `{src['project']}`, version {src['version']}",
        f"- URL: {src['url']}",
        f"- License: {src['license']}. Attribution: dataset by the Roboflow Universe user "
        f"`{src['workspace']}`, used under {src['license']}.",
        f"- Class mapping (by name): " + ", ".join(f"{k} -> {v}" for k, v in src["class_map_by_name"].items()),
        "",
        "## Raw export",
        f"- Images: {raw['images']} (original splits: {raw['images_per_original_split']})",
        f"- Dimensions: {st['dimensions']}",
        f"- Unreadable images: {len(raw['unreadable_images'])}; missing label files: "
        f"{len(raw['images_missing_label_file'])}; orphan label files: {len(raw['orphan_label_files'])}",
        f"- Label issues: {raw['label_issues'] or 'none'}",
        f"- Background images (no boxes): {st['background_images']}",
        "",
        "| Class | Instances | Images | Width px p10/p50/p90 | Height px p10/p50/p90 |",
        "|---|---|---|---|---|",
    ]
    for name, inst in st["instances_per_class"].items():
        bs = st["box_size_px"][name]
        fmt = lambda d: f"{d['p10']}/{d['p50']}/{d['p90']}" if d else "-"
        lines.append(f"| {name} | {inst} | {st['images_per_class'][name]} | {fmt(bs['width'])} | {fmt(bs['height'])} |")
    lines += [
        "",
        "## Duplicates and provenance",
        f"- Exact duplicates dropped: {len(dup['exact_dropped'])}",
        f"- Near-duplicate pairs ({dup['near_dup_hash']}): {dup['near_duplicate_pairs']} "
        f"({dup['near_duplicate_pairs_across_original_splits']} across the shipped splits)",
        f"- Temporal grouping: {prov['images_with_frame_number']} images with a frame number, "
        f"grouped in blocks of {prov['temporal_block_frames']} frames",
        f"- Groups: {prov['groups']}, largest {prov['largest_group']} images; sizes {prov['group_size_distribution']}",
        f"- Augmented originals: {prov['augmented_original_names']}; groups forced to train: {prov['groups_forced_to_train']}",
        f"- Unidentified provenance: {prov['unidentified'] or 'none'}",
        "",
        f"## Splits (rebuilt, seed {spl['seed_used']}, manifest sha256 `{spl['manifest_sha256'][:16]}`)",
        "",
        "| Split | Images | player | referee | ball | No-ball images |",
        "|---|---|---|---|---|---|",
    ]
    for s, ss in spl["stats"].items():
        ipc = ss["instances_per_class"]
        lines.append(f"| {s} | {ss['images']} | {ipc['player']} | {ipc['referee']} | {ipc['ball']} | "
                     f"{ss['images'] - ss['images_per_class']['ball']} |")
    bb = rep["ball_background"]
    lines += [
        "",
        "## Ball target background",
        f"- Images without a labelled ball: {bb['images_without_ball']} ({bb['share']:.1%}); "
        f"they stay as background with empty labels. Sample sheet: `{bb['sample_sheet']}`. "
        "Check it for visible but unlabelled balls.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=config.RAW_DIR, help="folder to search for the dataset")
    ap.add_argument("--out", type=Path, default=config.PROCESSED_DIR)
    ap.add_argument("--reports", type=Path, default=config.REPORTS_DIR)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    rep = run_pipeline(args.root, args.out, args.reports, args.seed)
    print(json.dumps({s: v["images"] for s, v in rep["splits"]["stats"].items()}))


if __name__ == "__main__":
    main()

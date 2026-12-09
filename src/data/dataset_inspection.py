"""Find a YOLO dataset by content, parse its labels and compute statistics.

Discovery does not depend on folder names: it looks for a YAML file with a
``names`` key and for images that have a matching label file, so the same code
works on ``data/raw/`` locally and on ``/kaggle/input/`` (including nesting).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, UnidentifiedImageError

from src.utils import config
from src.utils.helpers import dhash_bits, file_sha256, percentiles

Box = tuple[int, float, float, float, float]  # class id, x_center, y_center, w, h (normalised)


class DatasetDiscoveryError(RuntimeError):
    pass


@dataclass
class DatasetSource:
    root: Path
    yaml_path: Path | None
    names: dict[int, str] | None
    meta: dict = field(default_factory=dict)  # license, url, project, version ...
    images: list[tuple[Path, Path | None, str]] = field(default_factory=list)  # image, label, split
    orphan_labels: list[Path] = field(default_factory=list)


@dataclass
class ImageRecord:
    image: Path
    label: Path | None
    orig_split: str
    width: int = 0
    height: int = 0
    readable: bool = True
    boxes: list[Box] = field(default_factory=list)
    issues: Counter = field(default_factory=Counter)
    sha256: str = ""
    dhash: object = None  # numpy bool array

    @property
    def stem(self) -> str:
        return self.image.stem

    @property
    def original_name(self) -> str:
        """Roboflow original file name: the part before '.rf.'."""
        name = self.image.name
        sep = config.ROBOFLOW_SEPARATOR
        return name.split(sep)[0] if sep in name else self.image.stem


# ------------------------------------------------------------------ discovery
def _load_yaml(path: Path) -> dict | None:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    except (yaml.YAMLError, OSError):
        return None
    return data if isinstance(data, dict) else None


def _parse_names(raw) -> dict[int, str] | None:
    if isinstance(raw, list):
        return {i: str(n) for i, n in enumerate(raw)}
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    return None


def _label_for(image: Path) -> Path:
    """YOLO convention: replace the last 'images' path part with 'labels'."""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def _split_of(image: Path, root: Path) -> str:
    rel = image.relative_to(root).parts
    for i, part in enumerate(rel):
        if part.lower() == "images":
            return rel[i - 1] if i > 0 else ""
    return rel[0] if len(rel) > 1 else ""


def _has_image(folder: Path) -> bool:
    return any(p.suffix.lower() in config.IMAGE_EXTENSIONS for p in folder.rglob("*"))


def discover_dataset(search_root: Path) -> DatasetSource:
    """Find exactly one YOLO dataset under ``search_root``."""
    search_root = Path(search_root)
    if not search_root.exists():
        raise DatasetDiscoveryError(f"Search root does not exist: {search_root}")

    yamls = []
    for p in sorted(search_root.rglob("*")):
        if p.suffix.lower() in (".yaml", ".yml") and p.is_file():
            data = _load_yaml(p)
            # A YAML with no images below it (e.g. a copied data.yaml in a results
            # folder) is not a dataset.
            if data and "names" in data and _has_image(p.parent):
                yamls.append((p, data))

    if len(yamls) > 1:
        listing = "\n  ".join(str(p) for p, _ in yamls)
        raise DatasetDiscoveryError(
            f"Found {len(yamls)} dataset YAML files; keep exactly one dataset under "
            f"{search_root}:\n  {listing}"
        )

    if yamls:
        yaml_path, data = yamls[0]
        root = yaml_path.parent
        names = _parse_names(data.get("names"))
        meta = dict(data.get("roboflow") or {})
    else:
        yaml_path, names, meta = None, None, {}
        root = search_root

    images = [
        p for p in sorted(root.rglob("*"))
        if p.suffix.lower() in config.IMAGE_EXTENSIONS and p.is_file()
    ]
    if not images:
        raise DatasetDiscoveryError(f"No images found under {root}")

    pairs = []
    expected_labels = set()
    for img in images:
        lbl = _label_for(img)
        expected_labels.add(lbl.resolve())
        pairs.append((img, lbl if lbl.exists() else None, _split_of(img, root)))

    if yaml_path is None and not any(lbl for _, lbl, _ in pairs):
        raise DatasetDiscoveryError(f"Images found under {root} but no YOLO label files")

    orphans = [
        p for p in sorted(root.rglob("*.txt"))
        if any(part.lower() == "labels" for part in p.parts) and p.resolve() not in expected_labels
    ]

    # Plain-text dataset README files often carry the license.
    for readme in sorted(root.glob("README*.txt")):
        text = readme.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if line.lower().startswith("license:") and "license" not in meta:
                meta["license"] = line.split(":", 1)[1].strip()
        meta.setdefault("readme_title", text.splitlines()[0].lstrip("# ").strip() if text else "")

    return DatasetSource(root=root, yaml_path=yaml_path, names=names, meta=meta,
                         images=pairs, orphan_labels=orphans)


# ------------------------------------------------------------------ labels
def _bbox_from_tokens(coords: list[float]) -> tuple[float, float, float, float] | None:
    """Return (x1, y1, x2, y2) for a box (4 values) or a polygon (>= 3 points)."""
    if len(coords) == 4:
        xc, yc, w, h = coords
        if w < 0 or h < 0:
            return None
        return xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
    xs, ys = coords[0::2], coords[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def parse_label_text(text: str, width: int, height: int, num_classes: int | None) -> tuple[list[Box], Counter]:
    """Parse one YOLO label file. Polygons become boxes; slightly-outside boxes are
    clipped; malformed, far-outside and zero-area boxes are dropped and counted."""
    boxes: list[Box] = []
    issues: Counter = Counter()
    tol = config.CLIP_TOLERANCE
    for line in text.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        n = len(tokens)
        if not (n == 5 or (n >= 7 and (n - 1) % 2 == 0)):
            issues["malformed"] += 1
            continue
        try:
            cls = int(float(tokens[0]))
            coords = [float(t) for t in tokens[1:]]
            if float(tokens[0]) != cls:
                raise ValueError
        except ValueError:
            issues["malformed"] += 1
            continue
        if cls < 0 or (num_classes is not None and cls >= num_classes):
            issues["unknown_class_id"] += 1
            continue
        if n > 5:
            issues["polygon_converted"] += 1
        bb = _bbox_from_tokens(coords)
        if bb is None:
            issues["malformed"] += 1
            continue
        x1, y1, x2, y2 = bb
        if min(x1, y1) < -tol or max(x2, y2) > 1 + tol:
            issues["out_of_bounds"] += 1
            continue
        cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, 1.0), min(y2, 1.0)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            issues["clipped"] += 1
        w, h = cx2 - cx1, cy2 - cy1
        if w * width < config.MIN_BOX_SIZE_PX or h * height < config.MIN_BOX_SIZE_PX:
            issues["zero_area"] += 1
            continue
        boxes.append((cls, cx1 + w / 2, cy1 + h / 2, w, h))
    return boxes, issues


def load_records(source: DatasetSource, compute_hashes: bool = True) -> list[ImageRecord]:
    """Open every image once: size, file hash, perceptual hash and parsed labels."""
    nc = len(source.names) if source.names else None
    records = []
    for img, lbl, split in source.images:
        rec = ImageRecord(image=img, label=lbl, orig_split=split)
        try:
            with Image.open(img) as im:
                im.load()
                rec.width, rec.height = im.size
                if compute_hashes:
                    rec.dhash = dhash_bits(im, config.HASH_SIZE)
        except (UnidentifiedImageError, OSError):
            rec.readable = False
        if compute_hashes:
            rec.sha256 = file_sha256(img)
        if rec.readable and lbl is not None:
            text = lbl.read_text(encoding="utf-8", errors="replace")
            rec.boxes, rec.issues = parse_label_text(text, rec.width, rec.height, nc)
        records.append(rec)
    return records


# ------------------------------------------------------------------ statistics
def compute_stats(records: list[ImageRecord], names: dict[int, str]) -> dict:
    """Counts, dimensions, class distribution and box sizes in pixels."""
    dims = Counter(f"{r.width}x{r.height}" for r in records)
    instances: Counter = Counter()
    images_with: Counter = Counter()
    sizes: dict[str, dict[str, list[float]]] = {n: {"width": [], "height": [], "sqrt_area": []} for n in names.values()}
    for r in records:
        present = set()
        for cls, _, _, w, h in r.boxes:
            name = names[cls]
            instances[name] += 1
            present.add(name)
            wp, hp = w * r.width, h * r.height
            sizes[name]["width"].append(wp)
            sizes[name]["height"].append(hp)
            sizes[name]["sqrt_area"].append((wp * hp) ** 0.5)
        images_with.update(present)
    return {
        "images": len(records),
        "background_images": sum(1 for r in records if not r.boxes),
        "dimensions": dict(dims.most_common()),
        "instances_per_class": {n: instances.get(n, 0) for n in names.values()},
        "images_per_class": {n: images_with.get(n, 0) for n in names.values()},
        "box_size_px": {n: {k: percentiles(v) for k, v in s.items()} for n, s in sizes.items()},
    }


# ------------------------------------------------------------------ contact sheets
def save_class_contact_sheet(records: list[ImageRecord], out_path: Path, per_class: int | None = None) -> Path:
    """Crops of sample boxes per source class ID. Used when the export has no class
    names, so the user can name them (we never guess)."""
    per_class = per_class or config.CONTACT_SHEET_PER_CLASS
    by_cls: dict[int, list[tuple[ImageRecord, Box]]] = {}
    for r in records:
        for b in r.boxes:
            if len(by_cls.setdefault(b[0], [])) < per_class:
                by_cls[b[0]].append((r, b))
    cell = 96
    sheet = Image.new("RGB", (cell * per_class, cell * max(len(by_cls), 1)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, cls in enumerate(sorted(by_cls)):
        for col, (r, (_, xc, yc, w, h)) in enumerate(by_cls[cls]):
            with Image.open(r.image) as im:
                box = ((xc - w / 2) * r.width, (yc - h / 2) * r.height,
                       (xc + w / 2) * r.width, (yc + h / 2) * r.height)
                crop = im.convert("RGB").crop(tuple(int(v) for v in box))
                crop.thumbnail((cell, cell))
                sheet.paste(crop, (col * cell, row * cell))
        draw.text((2, row * cell + 2), f"id {cls}", fill="red")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)
    return out_path

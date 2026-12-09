"""Small generic helpers shared across the project."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def dhash_bits(image: Image.Image, hash_size: int) -> np.ndarray:
    """Difference hash as a flat boolean array of hash_size**2 bits."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    px = np.asarray(gray, dtype=np.int16)
    return (px[:, 1:] > px[:, :-1]).flatten()


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            out.setdefault(self.find(i), []).append(i)
        return out


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link when possible (fast, no extra disk), otherwise copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")


def percentiles(values: list[float] | np.ndarray, qs=(0, 10, 50, 90, 100)) -> dict[str, float] | None:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    return {f"p{q}": round(float(np.percentile(arr, q)), 2) for q in qs} | {
        "mean": round(float(arr.mean()), 2),
        "count": int(arr.size),
    }

# -*- coding: utf-8 -*-
"""Фиксированное разбиение датасета train/val/test.

Похожие снимки (dHash, расстояние <= 5) объединяются в одну группу,
и вся группа целиком попадает в один из сплитов — чтобы дубликаты
не утекали из train в val/test.
"""
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "data" / "images_all"
MASKS_DIR = ROOT / "data" / "masks"
OUT_PATH = ROOT / "data" / "splits.json"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SEED = 42
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
DHASH_THRESHOLD = 5


def find_image(stem: str):
    for ext in IMG_EXTS:
        p = IMAGES_DIR / (stem + ext)
        if p.exists():
            return p
    return None


def list_paired_stems():
    stems = []
    for f in sorted(IMAGES_DIR.iterdir()):
        if f.suffix.lower() in IMG_EXTS and (MASKS_DIR / (f.stem + ".png")).exists():
            stems.append(f.stem)
    return sorted(set(stems))


def dhash(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return (img[:, 1:] > img[:, :-1]).flatten()


def mask_fraction(stem: str) -> float:
    m = cv2.imread(str(MASKS_DIR / (stem + ".png")), cv2.IMREAD_GRAYSCALE)
    return float((m > 127).mean())


def main():
    stems = list_paired_stems()
    n = len(stems)
    hashes = {s: dhash(find_image(s)) for s in stems}

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if int((hashes[stems[i]] != hashes[stems[j]]).sum()) <= DHASH_THRESHOLD:
                union(i, j)

    clusters = defaultdict(list)
    for i, s in enumerate(stems):
        clusters[find(i)].append(s)
    groups = [sorted(v) for v in clusters.values()]
    groups.sort(key=lambda g: g[0])

    # Группы сортируем по доле маски (страта), внутри страты перемешиваем.
    fracs = {s: mask_fraction(s) for s in stems}
    bins = defaultdict(list)
    for g in groups:
        mean_f = float(np.mean([fracs[s] for s in g]))
        if mean_f == 0:
            key = 0
        elif mean_f <= 0.03:
            key = 1
        elif mean_f <= 0.10:
            key = 2
        elif mean_f <= 0.20:
            key = 3
        else:
            key = 4
        bins[key].append(g)

    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    ratios = {"train": 1.0 - VAL_SPLIT - TEST_SPLIT, "val": VAL_SPLIT, "test": TEST_SPLIT}

    for key in sorted(bins):
        gs = bins[key][:]
        rng.shuffle(gs)
        total = sum(len(g) for g in gs)
        counts = {"train": 0, "val": 0, "test": 0}
        for g in gs:
            # выбираем сплит с наибольшим дефицитом относительно целевой доли
            best = max(
                ("test", "val", "train"),
                key=lambda name: ratios[name] * total - counts[name],
            )
            splits[best].extend(g)
            counts[best] += len(g)

    for k in splits:
        splits[k] = sorted(splits[k])

    data = {
        "seed": SEED,
        "grouping": f"dHash hamming <= {DHASH_THRESHOLD}, groups kept within one split",
        "counts": {k: len(v) for k, v in splits.items()},
        "stems": {k: v for k, v in splits.items()},
    }
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", OUT_PATH)
    print("Groups:", len(groups), "| clusters with >1 image:", sum(len(g) > 1 for g in groups))
    print("Counts:", data["counts"])


if __name__ == "__main__":
    main()

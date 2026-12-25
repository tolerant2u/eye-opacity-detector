# -*- coding: utf-8 -*-
"""Классическая (без нейросети) автоматическая разметка помутнения роговицы.

Назначение: дать разметчику/врачу черновую маску, которую потом правят вручную
в `scripts/mask_editor.py`. НЕ использует текущую U-Net, поэтому разметка
остаётся независимой от модели.

Консервативный режим (по умолчанию):
- если круг роговицы (Hough) не найден — сохраняется ПУСТАЯ маска (а не весь кадр);
- маска строится только внутри найденного круга роговицы;
- если внутри круга нет подходящих по цвету/яркости областей — маска пустая.

Запуск:
    .venv\\Scripts\\python.exe scripts\\mask_script.py --images <папка_снимков> --out <папка_масок>
    .venv\\Scripts\\python.exe scripts\\mask_script.py --images ... --out ... --overwrite
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES_DIR = ROOT / "data" / "images_all"
DEFAULT_OUT_DIR = ROOT / "data" / "masks_auto"

# ================== НАСТРОЙКИ ЭВРИСТИКИ ==================
USE_CLAHE = True
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)

# Насколько "белёсое" (чем меньше, тем строже)
AB_CLOSE_THR = 16  # 10..28
# Насколько "яркое" (k больше -> строже, меньше масок)
K = 0.65           # 0.45..0.90
# Минимальная площадь компоненты (пиксели)
MIN_AREA = 80
# Морфология
OPEN_K = 3
CLOSE_K = 5
DILATE_ITERS = 1
# Hough ROI (поиск круга роговицы на уменьшенной копии)
HOUGH_DP = 1.2
HOUGH_PARAM1 = 120
HOUGH_PARAM2 = 28
HOUGH_MIN_R_FRAC = 0.18
HOUGH_MAX_R_FRAC = 0.48
HOUGH_MAX_SIDE = 1024

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_stems(images_dir: Path):
    stems = []
    for f in images_dir.iterdir():
        if f.is_file() and f.suffix.lower() in IMG_EXTS:
            stems.append(f.stem)
    return sorted(set(stems))


def find_image_for_stem(images_dir: Path, stem: str):
    for ext in IMG_EXTS:
        p = images_dir / (stem + ext)
        if p.exists():
            return p
    return None


def make_circular_roi(bgr: np.ndarray):
    """Вернуть маску круга роговицы в исходном размере или None, если круг не найден."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if USE_CLAHE:
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
        gray = clahe.apply(gray)

    scale = min(1.0, HOUGH_MAX_SIDE / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = gray
    sh, sw = small.shape[:2]
    min_r = max(8, int(min(sh, sw) * HOUGH_MIN_R_FRAC))
    max_r = max(min_r + 1, int(min(sh, sw) * HOUGH_MAX_R_FRAC))

    try:
        circles = cv2.HoughCircles(
            small, cv2.HOUGH_GRADIENT,
            dp=HOUGH_DP,
            minDist=max(20, int(min(sh, sw) * 0.15)),
            param1=HOUGH_PARAM1,
            param2=HOUGH_PARAM2,
            minRadius=min_r,
            maxRadius=max_r,
        )
    except Exception:
        circles = None
    if circles is None:
        return None

    cs = np.uint16(np.around(circles))[0]
    cs = sorted(cs, key=lambda c: int(c[2]), reverse=True)
    x, y, r = [float(v) for v in cs[0]]
    x /= scale
    y /= scale
    r = (r / scale) * 0.92  # чуть уменьшаем, чтобы не цеплять склеру/веки
    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(roi, (int(round(x)), int(round(y))), max(10, int(round(r))), 255, -1)
    return roi


def clahe_if_needed(gray: np.ndarray):
    if not USE_CLAHE:
        return gray
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    return clahe.apply(gray)


def connected_filter(mask255: np.ndarray, min_area: int):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask255, connectivity=8)
    if num <= 1:
        return np.zeros_like(mask255)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = np.where(areas >= int(min_area))[0] + 1
    if keep_ids.size == 0:
        return np.zeros_like(mask255)
    return np.isin(labels, keep_ids).astype(np.uint8) * 255


def auto_mask_for_image(bgr: np.ndarray, conservative: bool = True):
    """Вернуть (mask255, roi_found). В conservative-режиме без круга маска пустая."""
    h, w = bgr.shape[:2]
    roi = make_circular_roi(bgr)
    roi_found = roi is not None
    if roi is None:
        if conservative:
            return np.zeros((h, w), dtype=np.uint8), False
        roi = np.full((h, w), 255, dtype=np.uint8)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    L2 = clahe_if_needed(L)

    # "белёсость": a и b близко к 128 (нейтральный цвет)
    ab_close = ((np.abs(a.astype(np.int16) - 128) <= AB_CLOSE_THR) &
                (np.abs(b.astype(np.int16) - 128) <= AB_CLOSE_THR))

    L_roi = L2[roi > 0]
    if L_roi.size < 50:
        thr_L = 200
    else:
        thr_L = int(np.clip(np.percentile(L_roi, 85) + K * (np.percentile(L_roi, 95) - np.percentile(L_roi, 50)),
                            120, 245))
    bright = (L2 >= thr_L)
    m = (bright & ab_close & (roi > 0)).astype(np.uint8) * 255

    if OPEN_K and OPEN_K >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_K, OPEN_K))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    if CLOSE_K and CLOSE_K >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_K, CLOSE_K))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    if DILATE_ITERS > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m = cv2.dilate(m, k, iterations=DILATE_ITERS)

    m = connected_filter(m, MIN_AREA)
    m = cv2.bitwise_and(m, roi)
    return m, roi_found


def main():
    ap = argparse.ArgumentParser(description="Классическая автомаска помутнения роговицы")
    ap.add_argument("--images", default=str(DEFAULT_IMAGES_DIR), help="папка с обезличенными снимками")
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="папка для масок PNG")
    ap.add_argument("--overwrite", action="store_true", help="перезаписать уже существующие маски")
    ap.add_argument("--legacy-full-roi", action="store_true",
                    help="старое поведение: если круг не найден, анализировать весь кадр")
    args = ap.parse_args()

    images_dir = Path(args.images)
    out_dir = Path(args.out)
    if not images_dir.is_dir():
        raise SystemExit("Папка со снимками не найдена.")
    out_dir.mkdir(parents=True, exist_ok=True)

    stems = list_stems(images_dir)
    print(f"Найдено снимков: {len(stems)}")
    stats = {
        "mode": "legacy_full_roi" if args.legacy_full_roi else "conservative",
        "images_found": len(stems),
        "made": 0, "skipped_existing": 0, "errors": 0,
        "empty_no_circle": 0, "empty_no_opacity": 0, "non_empty": 0,
    }
    t0 = time.time()
    for i, stem in enumerate(stems, 1):
        img_path = find_image_for_stem(images_dir, stem)
        if img_path is None:
            continue
        out_path = out_dir / (stem + ".png")
        if out_path.exists() and not args.overwrite:
            stats["skipped_existing"] += 1
            continue
        try:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("imread failed")
            if args.legacy_full_roi:
                # старое поведение: без круга ROI = весь кадр
                m, _ = auto_mask_for_image(bgr, conservative=False)
                circle_found = True
            else:
                m, circle_found = auto_mask_for_image(bgr, conservative=True)
            cv2.imwrite(str(out_path), m)
            stats["made"] += 1
            if not circle_found:
                stats["empty_no_circle"] += 1
            elif int(np.count_nonzero(m)) == 0:
                stats["empty_no_opacity"] += 1
            else:
                stats["non_empty"] += 1
        except Exception:
            stats["errors"] += 1

    stats["seconds"] = round(time.time() - t0, 2)
    (out_dir / "mask_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: создано={stats['made']}, пропущено_существующих={stats['skipped_existing']}, "
          f"ошибок={stats['errors']}, непустых={stats['non_empty']}, "
          f"пустых_без_круга={stats['empty_no_circle']}, пустых_без_помутнения={stats['empty_no_opacity']}")
    print(f"Время: {stats['seconds']} с. Маски: {out_dir}")


if __name__ == "__main__":
    main()

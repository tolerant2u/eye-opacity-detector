# -*- coding: utf-8 -*-
"""Независимая проверка текущей U-Net на обезличенных снимках с ручными масками.

Скрипт локальный: читает images/ и masks_manual/ из рабочей папки, печатает только
агрегированные метрики (без изображений и персональных данных).
Архитектура и пороги соответствуют scripts/main.py (ResNet18 U-Net, TTA, adaptive threshold).

Пример:
    .venv\\Scripts\\python.exe scripts\\evaluate_on_manual_masks.py ^
        --images C:\\...\\cornea_anonymized_work\\images ^
        --masks  C:\\...\\cornea_anonymized_work\\masks_manual ^
        --roi full --save-json C:\\...\\cornea_anonymized_work\\eval_full.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_unet import ResNet18UNet, get_device  # noqa: E402

# Должно совпадать с scripts/main.py
UNET_INPUT_SIZE = 256
P95_SWITCH = 0.65
THR_STRICT = 0.65
THR_SENSITIVE = 0.50
THR_CLAMP_MIN = 0.25
THR_CLAMP_MAX = 0.90
MIN_AREA_STRICT = 200
MIN_AREA_SENSITIVE = 60
NOISE_FLOOR_PERCENT = 1.0
OPEN_KERNEL = (3, 3)
CLOSE_KERNEL = (3, 3)
DILATE_KERNEL = (3, 3)
DILATE_ITERS = 2
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def keep_large_components(mask255, min_area):
    m = (mask255 > 127).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask255, dtype=np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = np.where(areas >= int(min_area))[0] + 1
    if keep_ids.size == 0:
        return np.zeros_like(mask255, dtype=np.uint8)
    return np.isin(labels, keep_ids).astype(np.uint8) * 255


@torch.no_grad()
def predict_mask(model, device, bgr, roi_mask255, input_size=UNET_INPUT_SIZE):
    model.eval()
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
    x = small.astype(np.float32) / 255.0
    x_t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    ps = []
    for fh in (False, True):
        for fv in (False, True):
            xa = x_t
            if fh:
                xa = torch.flip(xa, dims=[3])
            if fv:
                xa = torch.flip(xa, dims=[2])
            p = torch.sigmoid(model(xa))
            if fh:
                p = torch.flip(p, dims=[3])
            if fv:
                p = torch.flip(p, dims=[2])
            ps.append(p)
    probs = torch.stack(ps, dim=0).mean(dim=0)[0, 0].detach().cpu().numpy()
    p95 = float(np.percentile(probs, 95))
    thr = THR_SENSITIVE if p95 < P95_SWITCH else THR_STRICT
    thr = float(np.clip(thr, THR_CLAMP_MIN, THR_CLAMP_MAX))
    mask_small = (probs >= thr).astype(np.uint8) * 255
    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
    mask = cv2.bitwise_and(mask, roi_mask255)
    min_area = MIN_AREA_SENSITIVE if p95 < P95_SWITCH else MIN_AREA_STRICT
    mask = keep_large_components(mask, min_area=min_area)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, OPEN_KERNEL), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, CLOSE_KERNEL), iterations=2)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, DILATE_KERNEL),
                      iterations=DILATE_ITERS)
    mask = cv2.bitwise_and(mask, roi_mask255)
    return mask, thr, p95, min_area


def load_mask(path, hw):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape[:2] != hw:
        m = cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8) * 255


def dice_score(pred, gt):
    ps, gs = int(pred.sum()), int(gt.sum())
    if ps == 0 and gs == 0:
        return 1.0
    if ps == 0 or gs == 0:
        return 0.0
    return 2.0 * int((pred & gt).sum()) / (ps + gs)


def hough_roi_small(bgr, max_side=512):
    """ROI-круг по Hough на уменьшенной копии (тот же принцип, что в mask_script)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    small = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    min_r = max(8, int(min(sh, sw) * 0.18))
    max_r = max(min_r + 1, int(min(sh, sw) * 0.48))
    try:
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=max(20, int(min(sh, sw) * 0.15)),
                                   param1=120, param2=28, minRadius=min_r, maxRadius=max_r)
    except Exception:
        circles = None
    if circles is None:
        return np.full((h, w), 255, np.uint8), False
    cs = sorted(np.uint16(np.around(circles))[0], key=lambda c: int(c[2]), reverse=True)
    x, y, r = [float(v) for v in cs[0]]
    x /= scale; y /= scale; r = (r / scale) * 0.92
    roi = np.zeros((h, w), np.uint8)
    cv2.circle(roi, (int(round(x)), int(round(y))), max(10, int(round(r))), 255, -1)
    return roi, True


def summarize(rows):
    n = len(rows)
    pos = [r for r in rows if r["gt_px"] > 0]
    emp = [r for r in rows if r["gt_px"] == 0]
    tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
    out = {
        "n": n,
        "dice_mean": float(np.mean([r["dice"] for r in rows])),
        "dice_median": float(np.median([r["dice"] for r in rows])),
        "dice_pos_mean": float(np.mean([r["dice"] for r in pos])) if pos else None,
        "n_pos": len(pos),
        "n_empty_gt": len(emp),
        "empty_fp_rate": float(np.mean([r["pred_px"] > 0 for r in emp])) if emp else None,
        "empty_pred_pct_mean": float(np.mean([r["pred_pct"] for r in emp])) if emp else None,
        "iou_micro": float(tp / (tp + fp + fn)) if (tp + fp + fn) else 1.0,
        "precision_micro": float(tp / (tp + fp)) if (tp + fp) else 1.0,
        "recall_micro": float(tp / (tp + fn)) if (tp + fn) else 1.0,
        "mae_pct": float(np.mean([abs(r["pred_pct"] - r["gt_pct"]) for r in rows])),
    }
    bins = [("empty", lambda x: x == 0), ("0-3%", lambda x: 0 < x <= 3), ("3-10%", lambda x: 3 < x <= 10),
            ("10-20%", lambda x: 10 < x <= 20), (">20%", lambda x: x > 20)]
    by = {}
    for name, fn_ in bins:
        sub = [r for r in rows if fn_(r["gt_pct"])]
        if sub:
            by[name] = {"n": len(sub), "dice": float(np.mean([r["dice"] for r in sub])),
                        "gt_pct": float(np.mean([r["gt_pct"] for r in sub])),
                        "pred_pct": float(np.mean([r["pred_pct"] for r in sub]))}
    out["by_gt_pct"] = by
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True, help="папка с ручными масками")
    ap.add_argument("--fallback-masks", default="", help="папка с авто-масками для пропущенных ручных")
    ap.add_argument("--model", default=str(ROOT / "models" / "unet_corneal_opacity.pt"))
    ap.add_argument("--roi", choices=["full", "hough"], default="full")
    ap.add_argument("--input-size", type=int, default=UNET_INPUT_SIZE, help="размер входа сети (256, 384, 512)")
    ap.add_argument("--ids-json", default="", help="необязательно: JSON со списками ID (например, finetune_splits.json)")
    ap.add_argument("--subset", default="new_test", help="ключ списка ID в --ids-json")
    ap.add_argument("--save-json", default="")
    args = ap.parse_args()

    images_dir = Path(args.images); masks_dir = Path(args.masks)
    fallback_dir = Path(args.fallback_masks) if args.fallback_masks else None
    device = get_device("auto")
    print("Device:", device)
    model = ResNet18UNet(encoder_weights=None)
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    stems = sorted({p.stem for p in images_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMG_EXTS})
    if args.ids_json:
        allowed = set(json.loads(Path(args.ids_json).read_text(encoding="utf-8"))[args.subset])
        stems = [s for s in stems if s in allowed]
    rows = []
    used_manual = 0; used_fallback = 0; skipped = 0; no_roi = 0
    t0 = time.time()
    for stem in stems:
        ip = next((images_dir / (stem + e) for e in IMG_EXTS if (images_dir / (stem + e)).exists()), None)
        if ip is None:
            continue
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            skipped += 1; continue
        h, w = bgr.shape[:2]
        gt = load_mask(masks_dir / (stem + ".png"), (h, w))
        if gt is not None:
            used_manual += 1
        elif fallback_dir is not None:
            gt = load_mask(fallback_dir / (stem + ".png"), (h, w))
            if gt is not None:
                used_fallback += 1
        if gt is None:
            skipped += 1; continue
        if args.roi == "full":
            roi = np.full((h, w), 255, np.uint8)
        else:
            roi, found = hough_roi_small(bgr)
            if not found:
                no_roi += 1
        roi_bool = roi > 127
        gt = cv2.bitwise_and(gt, roi)
        pred, thr, p95, min_area = predict_mask(model, device, bgr, roi, input_size=args.input_size)
        roi_area = int(roi_bool.sum())
        pred_pct = 100.0 * int((pred > 127).sum()) / max(roi_area, 1)
        adaptive_floor = max(NOISE_FLOOR_PERCENT, 50.0 / max(roi_area, 1) * 100.0)
        if pred_pct < adaptive_floor:
            pred[:] = 0
            pred_pct = 0.0
        gt_pct = 100.0 * int((gt > 127).sum()) / max(roi_area, 1)
        p = (pred > 127); g = (gt > 127)
        tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
        rows.append({"stem": stem, "dice": float(dice_score(p, g)), "gt_pct": gt_pct, "pred_pct": pred_pct,
                     "tp": tp, "fp": fp, "fn": fn, "gt_px": int(g.sum()), "pred_px": int(p.sum())})
    summary = summarize(rows)
    summary["roi_mode"] = args.roi
    summary["input_size"] = args.input_size
    summary["masks_from_manual"] = used_manual
    summary["masks_from_fallback"] = used_fallback
    summary["skipped"] = skipped
    summary["hough_no_circle_as_full"] = no_roi
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.save_json:
        Path(args.save_json).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
                                        encoding="utf-8")


if __name__ == "__main__":
    main()

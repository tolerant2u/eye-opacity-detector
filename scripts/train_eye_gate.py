# -*- coding: utf-8 -*-
"""Обучение лёгкого классификатора «передний отрезок глаза / не глаз» (MobileNetV2).

Положительный класс (глаз):
- старые данные: train/val/test из data/splits.json;
- новые обезличенные снимки: combined_new_splits.json (из рабочих папок).
Отрицательный класс (не глаз):
- Imagenette (публичный набор объектов/сцен, 160px) — случайная выборка;
- синтетические «не-глаза»: документы, шум/градиенты, fundus-подобные и OCT-подобные картинки.

YuNet (детектор лиц) обучать не нужно — он уже готов и используется отдельно.
Результат: models/eye_gate_mobilenet_v2.pt + models/eye_gate_meta.json (порог).
"""
import argparse
import os
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_unet import load_split, find_image_path, seed_everything, get_device  # noqa: E402
from eye_gate import make_gate_model, _normalize_tensor, GATE_INPUT, EYE_CLASS_INDEX  # noqa: E402

S = GATE_INPUT


def load_rgb224(path_or_img):
    if isinstance(path_or_img, (str, Path)):
        bgr = cv2.imread(str(path_or_img), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = path_or_img
    return cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA)


def load_new_image(work_dirs, sid):
    for wd in work_dirs:
        p = wd / "images" / (sid + ".jpg")
        if p.exists():
            return load_rgb224(p)
    return None


# ---------- синтетические «не-глаза» ----------
def _rand_color(rng, lo=0, hi=255):
    return tuple(int(v) for v in rng.integers(lo, hi + 1, size=3))


def synth_document(rng):
    bg = _rand_color(rng, 225, 255) if rng.random() < 0.7 else _rand_color(rng, 10, 60)
    img = np.full((S, S, 3), bg, dtype=np.uint8)
    fg = (25, 25, 30) if sum(bg) > 380 else (230, 230, 230)
    # шапка
    cv2.rectangle(img, (12, 12), (S - 12, 44), _rand_color(rng, 30, 200), -1)
    y = 60
    while y < S - 16:
        if rng.random() < 0.25:
            # таблица / блок
            x2 = int(rng.integers(80, S - 20))
            y2 = min(S - 10, y + int(rng.integers(25, 70)))
            cv2.rectangle(img, (16, y), (x2, y2), tuple(int(c) for c in fg), 2)
            for xx in range(60, x2 - 10, 40):
                cv2.line(img, (xx, y), (xx, y2), tuple(int(c) for c in fg), 1)
            y = y2 + 8
        else:
            n_lines = int(rng.integers(1, 4))
            for _ in range(n_lines):
                if y >= S - 10:
                    break
                x2 = int(rng.integers(40, S - 16))
                col = tuple(int(c) for c in fg)
                if rng.random() < 0.15:
                    col = _rand_color(rng, 20, 200)
                cv2.line(img, (16, y), (x2, y), col, int(rng.integers(2, 5)))
                y += int(rng.integers(7, 14))
            y += 4
    # штамп / цветной круг
    if rng.random() < 0.5:
        c = (int(rng.integers(40, S - 40)), int(rng.integers(40, S - 40)))
        cv2.circle(img, c, int(rng.integers(12, 35)), _rand_color(rng, 20, 220), 3)
    return img


def synth_noise(rng):
    kind = int(rng.integers(0, 5))
    if kind == 0:  # шум
        return rng.integers(0, 256, size=(S, S, 3), dtype=np.uint8)
    if kind == 1:  # градиент
        x = np.linspace(0, 255, S, dtype=np.float32)[None, :, None]
        y = np.linspace(0, 255, S, dtype=np.float32)[:, None, None]
        c1 = np.array(_rand_color(rng), dtype=np.float32)[None, None, :]
        c2 = np.array(_rand_color(rng), dtype=np.float32)[None, None, :]
        img = (c1 * (x / 255.0) * (y / 255.0) + c2 * (1 - x / 255.0) * (1 - y / 255.0))
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == 2:  # клетка / полосы
        img = np.full((S, S, 3), _rand_color(rng, 200, 255), dtype=np.uint8)
        c = _rand_color(rng, 0, 100)
        step = int(rng.integers(12, 32))
        for i in range(0, S, step):
            if rng.random() < 0.5:
                cv2.line(img, (0, i), (S, i), c, 2)
            else:
                cv2.line(img, (i, 0), (i, S), c, 2)
        return img
    if kind == 3:  # сплошной цвет / плавное пятно
        img = np.full((S, S, 3), _rand_color(rng), dtype=np.uint8)
        for _ in range(int(rng.integers(3, 8))):
            cv2.circle(img, (int(rng.integers(0, S)), int(rng.integers(0, S))),
                       int(rng.integers(15, 70)), _rand_color(rng), -1)
        return img
    # размытые фигуры
    img = np.full((S, S, 3), _rand_color(rng, 150, 255), dtype=np.uint8)
    for _ in range(int(rng.integers(4, 10))):
        x1, y1 = int(rng.integers(0, S)), int(rng.integers(0, S))
        x2, y2 = int(rng.integers(x1, S)), int(rng.integers(y1, S))
        cv2.rectangle(img, (x1, y1), (x2, y2), _rand_color(rng), -1)
    return cv2.GaussianBlur(img, (9, 9), 0)


def synth_fundus_like(rng):
    img = np.zeros((S, S, 3), dtype=np.uint8)
    cx, cy = S // 2 + int(rng.integers(-10, 11)), S // 2 + int(rng.integers(-10, 11))
    r = int(rng.integers(70, 98))
    base = np.array([int(rng.integers(110, 180)), int(rng.integers(35, 80)), int(rng.integers(15, 45))], dtype=np.float32)
    yy, xx = np.ogrid[:S, :S]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)
    mask = dist <= 1.0
    img[mask] = np.clip(base * (1.15 - 0.55 * dist[mask, None]), 0, 255).astype(np.uint8)
    # сосуды
    for _ in range(int(rng.integers(5, 11))):
        ang = rng.uniform(0, 2 * np.pi)
        p = np.array([cx, cy], dtype=np.float32)
        d = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)
        pts = [tuple(p.astype(int))]
        for _step in range(int(rng.integers(4, 10))):
            p = p + d * rng.uniform(7, 16) + np.array([-d[1], d[0]]) * rng.uniform(-8, 8)
            pts.append(tuple(p.astype(int)))
        col = (int(rng.integers(30, 80)), int(rng.integers(0, 25)), int(rng.integers(0, 20)))
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, int(rng.integers(1, 3)))
    # диск зрительного нерва
    cv2.circle(img, (cx + int(r * rng.uniform(-0.45, 0.45)), cy + int(r * rng.uniform(-0.3, 0.3))),
               int(rng.integers(9, 17)), (int(rng.integers(210, 245)), int(rng.integers(160, 210)), int(rng.integers(90, 150))), -1)
    img[~mask] = 0
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(img.astype(np.int16) + rng.integers(-8, 9, size=img.shape), 0, 255).astype(np.uint8)


def synth_oct_like(rng):
    g = np.full((S, S), int(rng.integers(5, 25)), dtype=np.float32)
    # слоистая полоса
    yy = np.arange(S)[:, None]
    layer = (np.exp(-((yy - S * 0.55) / 8.0) ** 2) * 170 +
             np.exp(-((yy - S * 0.65) / 5.0) ** 2) * 120 +
             np.exp(-((yy - S * 0.35) / 12.0) ** 2) * 60)
    g += layer + rng.normal(0, 12, size=(S, S))
    # тёмные полости
    for _ in range(int(rng.integers(2, 7))):
        cv2.ellipse(g, (int(rng.integers(20, S - 20)), int(rng.integers(int(S * 0.45), int(S * 0.7)))),
                    (int(rng.integers(8, 26)), int(rng.integers(4, 12))), 0, 0, 360,
                    float(rng.integers(0, 25)), -1)
    g = np.clip(g, 0, 235).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def make_synthetic_negatives(rng, n):
    items = []
    makers = [synth_document, synth_noise, synth_fundus_like, synth_oct_like]
    for i in range(n):
        fn = makers[i % len(makers)]
        items.append(fn(rng))
    return items


# ---------- аугментация (224x224 RGB uint8) ----------
def augment_img(img, rng):
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
    if rng.random() < 0.5:
        angle = float(rng.uniform(-10, 10))
        M = cv2.getRotationMatrix2D((S / 2.0, S / 2.0), angle, 1.0)
        img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.7:
        f = img.astype(np.float32)
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-15, 15))
        img = np.clip(f * alpha + beta, 0, 255).astype(np.uint8)
    return img


def make_batch(imgs, labels, indices, device, do_aug, rng):
    arr = np.empty((len(indices), S, S, 3), dtype=np.uint8)
    ys = np.empty((len(indices),), dtype=np.int64)
    for j, idx in enumerate(indices):
        im = imgs[idx]
        if do_aug:
            im = augment_img(im, rng)
        arr[j] = im
        ys[j] = labels[idx]
    x = _normalize_tensor(arr).to(device)
    y = torch.from_numpy(ys).to(device)
    return x, y


@torch.no_grad()
def predict_probs(model, imgs, labels, indices, device, batch_size=64):
    model.eval()
    ps, ys = [], []
    for st in range(0, len(indices), batch_size):
        idxs = indices[st:st + batch_size]
        arr = np.stack([imgs[i] for i in idxs])
        x = _normalize_tensor(arr).to(device)
        logits = model(x)
        ps.extend(torch.softmax(logits, dim=1)[:, EYE_CLASS_INDEX].detach().cpu().numpy().tolist())
        ys.extend([labels[i] for i in idxs])
    ps = np.array(ps); ys = np.array(ys)
    return ps, ys


def metrics_at(ps, ys, thr):
    pred = (ps >= thr).astype(int)
    tp = int(((pred == 1) & (ys == 1)).sum()); fn = int(((pred == 0) & (ys == 1)).sum())
    tn = int(((pred == 0) & (ys == 0)).sum()); fp = int(((pred == 1) & (ys == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": round(float(sens), 4), "specificity": round(float(spec), 4),
            "balanced_accuracy": round(float((sens + spec) / 2), 4)}


def roc_auc(ps, ys):
    # rank-based AUC (Mann-Whitney)
    order = np.argsort(ps)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(ps) + 1)
    # ties average
    vals = ps[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = int((ys == 1).sum()); n0 = int((ys == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    return float((ranks[ys == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def choose_threshold(ps, ys, target_sensitivity=0.995):
    best = None
    for thr in np.round(np.arange(0.02, 0.99, 0.01), 2):
        m = metrics_at(ps, ys, thr)
        if m["sensitivity"] >= target_sensitivity:
            key = (m["specificity"], m["sensitivity"], -abs(float(thr) - 0.5))
            if best is None or key > best[0]:
                best = (key, float(thr), m)
    if best is None:
        # fallback: максимум сбалансированной точности
        for thr in np.round(np.arange(0.02, 0.99, 0.01), 2):
            m = metrics_at(ps, ys, thr)
            key = (m["balanced_accuracy"], m["sensitivity"])
            if best is None or key > best[0]:
                best = (key, float(thr), m)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-data", default=os.environ.get("EYE_GATE_DATA", str(ROOT / "data" / "gate_data")))
    ap.add_argument("--work1", default=os.environ.get("CORNEA_WORK1", str(ROOT / "data" / "cornea_work")))
    ap.add_argument("--work2", default=os.environ.get("CORNEA_WORK2", str(ROOT / "data" / "cornea_work_b2")))
    ap.add_argument("--splits", default=str(ROOT / "data" / "combined_new_splits.json"))
    ap.add_argument("--out", default=str(ROOT / "models" / "eye_gate_mobilenet_v2.pt"))
    ap.add_argument("--meta", default=str(ROOT / "models" / "eye_gate_meta.json"))
    ap.add_argument("--history", default=str(ROOT / "models" / "eye_gate_history.json"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--samples-per-epoch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--device", choices=["auto", "dml", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    seed_everything(args.seed)
    rng_py = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)
    gate_data = Path(args.gate_data)
    work_dirs = [Path(args.work1), Path(args.work2)]
    device = get_device(args.device)
    print("Device:", device, flush=True)

    t0 = time.time()
    # ---------- положительные: глаза ----------
    old_tr, old_va, old_te = load_split()
    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    pos = {"train": [], "val": [], "test": []}
    for s in old_tr:
        p = load_rgb224(find_image_path(s))
        if p is not None: pos["train"].append(p)
    for s in old_va:
        p = load_rgb224(find_image_path(s))
        if p is not None: pos["val"].append(p)
    for s in old_te:
        p = load_rgb224(find_image_path(s))
        if p is not None: pos["test"].append(p)
    for split_name, key in (("train", "new_train"), ("val", "new_val"), ("test", "new_test")):
        for sid in sp[key]:
            p = load_new_image(work_dirs, sid)
            if p is not None: pos[split_name].append(p)
    print("Eye positives loaded:", {k: len(v) for k, v in pos.items()}, flush=True)

    # ---------- отрицательные: Imagenette ----------
    img_root = gate_data / "imagenette2-160"
    if not img_root.exists():
        raise SystemExit("Нет Imagenette в gate_data. Запустите один раз загрузку Imagenette 160px.")
    paths = []
    for sub in ("train", "val"):
        d = img_root / sub
        if d.exists():
            for p in d.rglob("*"):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    paths.append(p)
    rng_py.shuffle(paths)
    need_neg_imagenette = (1000, 200, 200)
    neg_img = {"train": [], "val": [], "test": []}
    it = iter(paths)
    for split_name, n in zip(("train", "val", "test"), need_neg_imagenette):
        while len(neg_img[split_name]) < n:
            try:
                p = next(it)
            except StopIteration:
                break
            im = load_rgb224(p)
            if im is not None:
                neg_img[split_name].append(im)
    print("Imagenette negatives loaded:", {k: len(v) for k, v in neg_img.items()}, flush=True)

    # ---------- отрицательные: синтетика ----------
    syn_counts = {"train": 160, "val": 30, "test": 30}
    neg_syn = {k: make_synthetic_negatives(rng_np, n) for k, n in syn_counts.items()}
    print("Synthetic negatives:", {k: len(v) for k, v in neg_syn.items()}, flush=True)

    # ---------- собираем наборы: сначала положительные, потом отрицательные ----------
    data = {}
    for split_name in ("train", "val", "test"):
        p = pos[split_name]; n1 = neg_img[split_name]; n2 = neg_syn[split_name]
        data[split_name] = (p + n1 + n2, [1] * len(p) + [0] * (len(n1) + len(n2)),
                            len(p), len(n1) + len(n2))
    for k, (imgs, labs, np_, nn_) in data.items():
        print(f"{k}: total={len(imgs)} eye={np_} non-eye={nn_}", flush=True)
    print(f"Data ready in {time.time() - t0:.1f}s", flush=True)

    # ---------- модель ----------
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    in_f = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_f, 2)
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    tr_imgs, tr_labs, n_pos_tr, n_neg_tr = data["train"]
    va_imgs, va_labs, _, _ = data["val"]
    te_imgs, te_labs, _, _ = data["test"]
    val_indices = list(range(len(va_imgs)))
    te_indices = list(range(len(te_imgs)))

    best_bal = -1.0
    best_epoch = 0
    history = []
    out_path = Path(args.out)
    half = args.samples_per_epoch // 2
    print(f"Train MobileNetV2: epochs={args.epochs}, batch={args.batch_size}, "
          f"samples/epoch={args.samples_per_epoch}, lr={args.lr}", flush=True)
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        pos_ids = rng_np.integers(0, n_pos_tr, size=half).tolist()
        neg_ids = rng_np.integers(n_pos_tr, n_pos_tr + n_neg_tr, size=args.samples_per_epoch - half).tolist()
        order = pos_ids + neg_ids
        rng_py.shuffle(order)
        losses = []
        for st in range(0, len(order), args.batch_size):
            idxs = order[st:st + args.batch_size]
            x, y = make_batch(tr_imgs, tr_labs, idxs, device, True, rng_py)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        ps_val, ys_val = predict_probs(model, va_imgs, va_labs, val_indices, device, batch_size=64)
        m_val = metrics_at(ps_val, ys_val, 0.5)
        bal = m_val["balanced_accuracy"]
        improved = bal > best_bal + 1e-4
        if improved:
            best_bal = bal; best_epoch = epoch
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_path)
        rec = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5),
               "val_sens@0.5": m_val["sensitivity"], "val_spec@0.5": m_val["specificity"],
               "val_bal_acc": bal, "sec": round(time.time() - t_ep, 1), "best": improved}
        history.append(rec)
        Path(args.history).write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{epoch:02d}/{args.epochs}] tr={rec['train_loss']:.4f} valSens={m_val['sensitivity']:.4f} "
              f"valSpec={m_val['specificity']:.4f} bal={bal:.4f} {rec['sec']}s {'*' if improved else ''}",
              flush=True)

    print(f"\nBest epoch: {best_epoch}, val balanced acc={best_bal:.4f} -> {out_path}", flush=True)
    model.load_state_dict(torch.load(out_path, map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()
    ps_val, ys_val = predict_probs(model, va_imgs, va_labs, val_indices, device, batch_size=64)
    ps_te, ys_te = predict_probs(model, te_imgs, te_labs, te_indices, device, batch_size=64)
    thr, m_val_thr = choose_threshold(ps_val, ys_val, target_sensitivity=0.995)
    m_te_thr = metrics_at(ps_te, ys_te, thr)
    m_val_50 = metrics_at(ps_val, ys_val, 0.5)
    m_te_50 = metrics_at(ps_te, ys_te, 0.5)
    auc_val = roc_auc(ps_val, ys_val)
    auc_te = roc_auc(ps_te, ys_te)
    meta = {
        "model": "MobileNetV2", "input_size": GATE_INPUT, "eye_class_index": EYE_CLASS_INDEX,
        "eye_threshold": round(float(thr), 4),
        "threshold_policy": "max specificity on val subject to sensitivity >= 0.995",
        "val": {"n_pos": int((ys_val == 1).sum()), "n_neg": int((ys_val == 0).sum()),
                "at_threshold": m_val_thr, "at_0.5": m_val_50, "auc": round(auc_val, 5) if auc_val else None},
        "test": {"n_pos": int((ys_te == 1).sum()), "n_neg": int((ys_te == 0).sum()),
                 "at_threshold": m_te_thr, "at_0.5": m_te_50, "auc": round(auc_te, 5) if auc_te else None},
        "quality_thresholds_note": "heuristics in eye_gate.py (hard/limited)",
    }
    Path(args.meta).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("Saved:", out_path, args.meta, flush=True)


if __name__ == "__main__":
    main()

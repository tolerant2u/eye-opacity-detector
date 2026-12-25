# -*- coding: utf-8 -*-
"""Обучение U-Net с pretrained-энкодером ResNet18 (segmentation_models_pytorch).

Особенности:
- фиксированный сплит из data/splits.json (дубликаты не утекают между выборками);
- аугментации: флипы, поворот ±15°, яркость/контраст/гамма, шум, лёгкое размытие;
- DirectML (AMD) с откатом на CPU;
- выбор лучшей модели по val Dice, ReduceLROnPlateau, early stopping;
- в конце — полная оценка train/val/test.

Запуск:
    .venv\\Scripts\\python.exe scripts\\train_unet.py
    .venv\\Scripts\\python.exe scripts\\train_unet.py --device cpu --epochs 60
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "data" / "images_all"
MASKS_DIR = ROOT / "data" / "masks"
SPLITS_PATH = ROOT / "data" / "splits.json"
OUT_DIR = ROOT / "models"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

IMG_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ===================== МОДЕЛЬ =====================
class ResNet18UNet(smp.Unet):
    """U-Net с pretrained ResNet18; нормализация ImageNet внутри forward."""

    def __init__(self, encoder_weights=None):
        super().__init__(
            encoder_name="resnet18",
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
        )

    def forward(self, x):
        mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
        std = x.new_tensor(STD).view(1, 3, 1, 1)
        return super().forward((x - mean) / std)


# ===================== ДАННЫЕ =====================
def find_image_path(stem: str):
    for ext in IMG_EXTS:
        p = IMAGES_DIR / (stem + ext)
        if p.exists():
            return p
    return None


def load_split():
    data = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    stems = data["stems"]
    return stems["train"], stems["val"], stems["test"]


def load_arrays(stems, img_size=IMG_SIZE):
    """Заранее читаем все снимки в img_size x img_size RGB uint8 и маски 0/1."""
    n = len(stems)
    images = np.zeros((n, img_size, img_size, 3), dtype=np.uint8)
    masks = np.zeros((n, img_size, img_size), dtype=np.uint8)
    for i, s in enumerate(stems):
        ip = find_image_path(s)
        bgr = cv2.imread(str(ip))
        mk = cv2.imread(str(MASKS_DIR / (s + ".png")), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mk is None:
            raise RuntimeError(f"Не читается пара: {s}")
        bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(mk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        images[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        masks[i] = (mk > 127).astype(np.uint8)
    return images, masks


def augment(img, mask):
    """img: HxWx3 RGB uint8, mask: HxW uint8 {0,1}. Возвращает копии."""
    if random.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if random.random() < 0.2:
        img = np.ascontiguousarray(img[::-1, :])
        mask = np.ascontiguousarray(mask[::-1, :])
    if random.random() < 0.7:
        angle = random.uniform(-15.0, 15.0)
        if abs(angle) > 0.3:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if random.random() < 0.6:
        f = img.astype(np.float32)
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-18.0, 18.0)
        f = np.clip(f * alpha + beta, 0, 255)
        if random.random() < 0.35:
            gamma = random.uniform(0.8, 1.25)
            f = 255.0 * np.power(np.clip(f / 255.0, 0, 1), gamma)
        img = f.astype(np.uint8)
    if random.random() < 0.15:
        noise = np.random.normal(0.0, random.uniform(2.0, 6.0), img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.15:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, mask


def make_batch(images, masks, indices, device, do_augment):
    h, w = images.shape[1], images.shape[2]
    xs = np.empty((len(indices), h, w, 3), dtype=np.float32)
    ys = np.empty((len(indices), 1, h, w), dtype=np.float32)
    for j, idx in enumerate(indices):
        img, mask = images[idx], masks[idx]
        if do_augment:
            img, mask = augment(img, mask)
        xs[j] = img.astype(np.float32) / 255.0
        ys[j, 0] = mask.astype(np.float32)
    x = torch.from_numpy(xs).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(ys).contiguous()
    return x.to(device), y.to(device)


# ===================== LOSS =====================
class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=1.0, smooth=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice.mean()


# ===================== МЕТРИКИ =====================
def dice_score(pred, gt):
    """pred, gt: bool 2D. Пустая GT и пустой прогноз = 1."""
    ps, gs = int(pred.sum()), int(gt.sum())
    if gs == 0 and ps == 0:
        return 1.0
    if gs == 0 or ps == 0:
        return 0.0
    return 2.0 * int((pred & gt).sum()) / (ps + gs)


def summarize(rows):
    n = len(rows)
    if n == 0:
        return {}
    pos = [r for r in rows if not r["empty_gt"]]
    emp = [r for r in rows if r["empty_gt"]]
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    inter = tp
    union = tp + fp + fn
    return {
        "n": n,
        "dice_mean": float(np.mean([r["dice"] for r in rows])),
        "dice_median": float(np.median([r["dice"] for r in rows])),
        "dice_pos_mean": float(np.mean([r["dice"] for r in pos])) if pos else None,
        "n_pos": len(pos),
        "n_empty": len(emp),
        "empty_fp_rate": float(np.mean([r["pred_frac"] > 1e-9 for r in emp])) if emp else None,
        "empty_pred_frac_mean": float(np.mean([r["pred_frac"] for r in emp])) if emp else None,
        "iou_micro": float(inter / union) if union else 1.0,
        "precision_micro": float(tp / (tp + fp)) if (tp + fp) else 1.0,
        "recall_micro": float(tp / (tp + fn)) if (tp + fn) else 1.0,
        "mae_frac": float(np.mean([abs(r["pred_frac"] - r["gt_frac"]) for r in rows])),
    }


@torch.no_grad()
def predict_probs(model, images, masks, indices, device, batch_size, tta=False):
    """Возвращает список словарей с вероятностями/метриками для каждого индекса."""
    model.eval()
    out = []
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        x = np.stack([images[i].astype(np.float32) / 255.0 for i in batch_idx])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
        if not tta:
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy()[:, 0]
        else:
            acc = None
            for fh in (False, True):
                for fv in (False, True):
                    xa = x
                    if fh:
                        xa = torch.flip(xa, dims=[3])
                    if fv:
                        xa = torch.flip(xa, dims=[2])
                    p = torch.sigmoid(model(xa))
                    if fh:
                        p = torch.flip(p, dims=[3])
                    if fv:
                        p = torch.flip(p, dims=[2])
                    p = p.cpu().numpy()[:, 0]
                    acc = p if acc is None else acc + p
            probs = acc / 4.0
        for j, idx in enumerate(batch_idx):
            out.append((idx, probs[j]))
    return out


def build_rows(probs_by_index, masks, indices, threshold=0.5, adaptive=False):
    rows = []
    for idx in indices:
        p = probs_by_index[idx]
        gt = masks[idx].astype(bool)
        thr = threshold
        if adaptive:
            p95 = float(np.percentile(p, 95))
            thr = 0.45 if p95 < 0.65 else 0.65
        pred = p >= thr
        tp = int((pred & gt).sum())
        fp = int((pred & ~gt).sum())
        fn = int((~pred & gt).sum())
        rows.append({
            "stem": None,
            "dice": float(dice_score(pred, gt)),
            "gt_frac": float(gt.mean()),
            "pred_frac": float(pred.mean()),
            "tp": tp, "fp": fp, "fn": fn,
            "empty_gt": bool(gt.sum() == 0),
        })
    return rows


@torch.no_grad()
def evaluate_val(model, images, masks, indices, device, batch_size, loss_fn):
    """Быстрая оценка на val: loss и Dice@0.5 без TTA."""
    model.eval()
    losses = []
    rows = []
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        x, y = make_batch(images, masks, batch_idx, device, do_augment=False)
        logits = model(x)
        loss = loss_fn(logits, y)
        losses.append(float(loss.detach().cpu()))
        probs = torch.sigmoid(logits).cpu().numpy()[:, 0]
        for j, idx in enumerate(batch_idx):
            gt = masks[idx].astype(bool)
            pred = probs[j] >= 0.5
            tp = int((pred & gt).sum())
            fp = int((pred & ~gt).sum())
            fn = int((~pred & gt).sum())
            rows.append({
                "stem": None,
                "dice": float(dice_score(pred, gt)),
                "gt_frac": float(gt.mean()),
                "pred_frac": float(pred.mean()),
                "tp": tp, "fp": fp, "fn": fn,
                "empty_gt": bool(gt.sum() == 0),
            })
    return float(np.mean(losses)), summarize(rows)


# ===================== ОБУЧЕНИЕ =====================
def get_device(choice="auto"):
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if choice in ("auto", "dml", "cuda"):
        if torch.cuda.is_available() and choice != "dml":
            return torch.device("cuda")
        try:
            import torch_directml
            if torch_directml.device_count() > 0:
                return torch_directml.device()
        except Exception as e:
            print("DirectML недоступен:", e)
    return torch.device("cpu")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, images, masks, indices, device, batch_size, opt, loss_fn):
    model.train()
    order = indices[:]
    random.shuffle(order)
    losses = []
    for start in range(0, len(order), batch_size):
        batch_idx = order[start:start + batch_size]
        x, y = make_batch(images, masks, batch_idx, device, do_augment=True)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--device", choices=["auto", "dml", "cuda", "cpu"], default="auto")
    # По умолчанию сохраняем сразу в основной файл модели, который грузит main.py.
    # Перед переобучением старую модель можно сохранить как unet_corneal_opacity_old_unet.pt.
    ap.add_argument("--model-name", default="unet_corneal_opacity.pt")
    ap.add_argument("--history-name", default="train_history_resnet18.json")
    ap.add_argument("--metrics-name", default="metrics_resnet18.json")
    args = ap.parse_args()

    seed_everything(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / args.model_name
    history_path = OUT_DIR / args.history_name
    metrics_path = OUT_DIR / args.metrics_name

    device = get_device(args.device)
    print("Device:", device, flush=True)

    train_stems, val_stems, test_stems = load_split()
    all_stems = train_stems + val_stems + test_stems
    print(f"Split: train={len(train_stems)} val={len(val_stems)} test={len(test_stems)}", flush=True)
    t0 = time.time()
    images, masks = load_arrays(all_stems)
    print(f"Loaded {len(all_stems)} images in {time.time() - t0:.1f}s", flush=True)

    train_idx = list(range(0, len(train_stems)))
    val_idx = list(range(len(train_stems), len(train_stems) + len(val_stems)))
    test_idx = list(range(len(train_stems) + len(val_stems), len(all_stems)))

    model = ResNet18UNet(encoder_weights="imagenet").to(device)
    loss_fn = DiceBCELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=4, min_lr=1e-6
    )

    best_dice = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []

    print(f"Training {args.epochs} epochs, batch={args.batch_size}, lr={args.lr}", flush=True)
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        tr_loss = train_epoch(model, images, masks, train_idx, device, args.batch_size, opt, loss_fn)
        val_loss, val_m = evaluate_val(model, images, masks, val_idx, device, args.batch_size, loss_fn)
        val_dice = val_m["dice_mean"]
        lr_now = opt.param_groups[0]["lr"]
        scheduler.step(val_dice)

        improved = val_dice > best_dice + 1e-4
        if improved:
            best_dice = val_dice
            best_epoch = epoch
            bad_epochs = 0
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(state, best_path)
        else:
            bad_epochs += 1

        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_dice": round(val_dice, 5),
            "val_dice_pos": None if val_m["dice_pos_mean"] is None else round(val_m["dice_pos_mean"], 5),
            "val_empty_fp_rate": val_m["empty_fp_rate"],
            "val_empty_pred_pct": None if val_m["empty_pred_frac_mean"] is None else round(val_m["empty_pred_frac_mean"] * 100, 3),
            "lr": lr_now,
            "sec": round(time.time() - t_ep, 2),
            "best": improved,
        }
        history.append(rec)
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{epoch:02d}/{args.epochs}] tr={tr_loss:.4f} val={val_loss:.4f} "
            f"valDice={val_dice:.4f} posDice={rec['val_dice_pos']} "
            f"emptyFP%={rec['val_empty_pred_pct']} lr={lr_now:.2e} "
            f"time={rec['sec']}s {'*' if improved else ''}",
            flush=True,
        )

        if bad_epochs >= args.patience:
            print(f"Early stopping: нет улучшений {args.patience} эпох. Лучшая эпоха: {best_epoch}", flush=True)
            break

    print(f"\nBest val Dice: {best_dice:.4f} (epoch {best_epoch}) -> {best_path}", flush=True)

    # Финальная оценка лучшей модели
    state = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # вероятности без TTA и с TTA
    probs_raw = {}
    probs_tta = {}
    for name, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        for i, p in predict_probs(model, images, masks, idxs, device, args.batch_size, tta=False):
            probs_raw[i] = p
        for i, p in predict_probs(model, images, masks, idxs, device, args.batch_size, tta=True):
            probs_tta[i] = p

    metrics = {}
    for name, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        metrics[name] = {
            "raw_0.50": summarize(build_rows(probs_raw, masks, idxs, 0.50, False)),
            "tta_0.50": summarize(build_rows(probs_tta, masks, idxs, 0.50, False)),
            "tta_adaptive": summarize(build_rows(probs_tta, masks, idxs, None, True)),
        }

    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINAL METRICS (best checkpoint) ===")
    for name in ("train", "val", "test"):
        for tag in ("raw_0.50", "tta_0.50", "tta_adaptive"):
            m = metrics[name][tag]
            print(
                f"{name:5s} {tag:12s} n={m['n']:3d} Dice={m['dice_mean']:.3f} "
                f"posDice={m['dice_pos_mean']:.3f} IoU={m['iou_micro']:.3f} "
                f"P={m['precision_micro']:.3f} R={m['recall_micro']:.3f} "
                f"MAE%={m['mae_frac']*100:.2f} emptyFP={m['empty_fp_rate']} "
                f"emptyPred%={None if m['empty_pred_frac_mean'] is None else round(m['empty_pred_frac_mean']*100, 2)}",
                flush=True,
            )
    print("Metrics saved:", metrics_path)


if __name__ == "__main__":
    main()

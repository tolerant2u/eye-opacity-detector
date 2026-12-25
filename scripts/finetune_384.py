# -*- coding: utf-8 -*-
"""Fine-tune combined-модели на входе 384x384 (для мелких помутнений).

Старт: models/unet_corneal_opacity_combined.pt (обучена на 256).
Данные и split те же: старые 275/58/60 + новые 150/34/50.
Результат сохраняется отдельно: models/unet_corneal_opacity_combined384.pt.
"""
import argparse
import os
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_unet import (  # noqa: E402
    ResNet18UNet, DiceBCELoss, load_split, load_arrays, seed_everything,
    get_device, train_epoch, evaluate_val, predict_probs, build_rows, summarize,
)
from finetune_unet import print_metrics  # noqa: E402


def load_new_arrays_multi(work_dirs, stems, img_size):
    n = len(stems)
    images = np.zeros((n, img_size, img_size, 3), dtype=np.uint8)
    masks = np.zeros((n, img_size, img_size), dtype=np.uint8)
    fallback = 0
    for i, s in enumerate(stems):
        found = None
        for wd in work_dirs:
            ip = wd / "images" / (s + ".jpg")
            if ip.exists():
                mp = wd / "masks_manual" / (s + ".png")
                if not mp.exists():
                    mp = wd / "masks_auto" / (s + ".png")
                    fallback += 1
                found = (ip, mp)
                break
        if found is None:
            raise RuntimeError(f"Не найден снимок {s} в рабочих папках")
        ip, mp = found
        bgr = cv2.imread(str(ip))
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mk is None:
            raise RuntimeError(f"Не читается пара для {s}")
        bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(mk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        images[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        masks[i] = (mk > 127).astype(np.uint8)
    return images, masks, fallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--work1", default=os.environ.get("CORNEA_WORK1", str(ROOT / "data" / "cornea_work")))
    ap.add_argument("--work2", default=os.environ.get("CORNEA_WORK2", str(ROOT / "data" / "cornea_work_b2")))
    ap.add_argument("--splits", default=str(ROOT / "data" / "combined_new_splits.json"))
    ap.add_argument("--init-model", default=str(ROOT / "models" / "unet_corneal_opacity_combined.pt"))
    ap.add_argument("--out-model", default=str(ROOT / "models" / "unet_corneal_opacity_combined384.pt"))
    ap.add_argument("--history", default=str(ROOT / "models" / "combined384_history.json"))
    ap.add_argument("--metrics", default=str(ROOT / "models" / "combined384_metrics.json"))
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--new-repeat", type=int, default=2)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--device", choices=["auto", "dml", "cuda", "cpu"], default="auto")
    args = ap.parse_args()
    S = args.img_size

    seed_everything(args.seed)
    work_dirs = [Path(args.work1), Path(args.work2)]
    device = get_device(args.device)
    print(f"Device: {device}; input size: {S}x{S}", flush=True)

    t0 = time.time()
    old_train, old_val, old_test = load_split()
    old_stems = old_train + old_val + old_test
    old_images, old_masks = load_arrays(old_stems, img_size=S)
    n_ot, n_ov = len(old_train), len(old_val)
    old_train_idx = list(range(0, n_ot))
    old_val_idx = list(range(n_ot, n_ot + n_ov))
    old_test_idx = list(range(n_ot + n_ov, len(old_stems)))

    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    new_train, new_val, new_test = sp["new_train"], sp["new_val"], sp["new_test"]
    order = new_train + new_val + new_test
    new_images, new_masks, fallback = load_new_arrays_multi(work_dirs, order, S)
    off = len(old_stems)
    new_train_idx = list(range(off, off + len(new_train)))
    new_val_idx = list(range(off + len(new_train), off + len(new_train) + len(new_val)))
    new_test_idx = list(range(off + len(new_train) + len(new_val), off + len(order)))
    print(f"Loaded in {time.time() - t0:.1f}s. Old: {n_ot}/{n_ov}/{len(old_test)}; "
          f"New: {len(new_train)}/{len(new_val)}/{len(new_test)} (fallback: {fallback})", flush=True)

    images = np.concatenate([old_images, new_images], axis=0)
    masks = np.concatenate([old_masks, new_masks], axis=0)
    train_order = old_train_idx + new_train_idx * args.new_repeat

    model = ResNet18UNet(encoder_weights=None)
    state = torch.load(args.init_model, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    loss_fn = DiceBCELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    out_model = Path(args.out_model)
    best_score = -1.0
    best_epoch = 0
    bad = 0
    history = []
    print(f"Fine-tune {S}px: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}, "
          f"new_repeat={args.new_repeat}", flush=True)
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        tr_loss = train_epoch(model, images, masks, train_order, device, args.batch_size, opt, loss_fn)
        old_loss, old_m = evaluate_val(model, images, masks, old_val_idx, device, args.batch_size, loss_fn)
        new_loss, new_m = evaluate_val(model, images, masks, new_val_idx, device, args.batch_size, loss_fn)
        old_dice = old_m["dice_mean"]
        new_dice = new_m["dice_mean"]
        score = 0.5 * (old_dice + new_dice)
        lr_now = opt.param_groups[0]["lr"]
        scheduler.step(score)
        improved = score > best_score + 1e-4
        if improved:
            best_score = score
            best_epoch = epoch
            bad = 0
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_model)
        else:
            bad += 1
        rec = {
            "epoch": epoch, "train_loss": round(tr_loss, 5),
            "old_val_dice": round(old_dice, 5), "new_val_dice": round(new_dice, 5),
            "new_val_pos_dice": round(new_m["dice_pos_mean"], 5) if new_m["dice_pos_mean"] is not None else None,
            "old_val_pos_dice": round(old_m["dice_pos_mean"], 5) if old_m["dice_pos_mean"] is not None else None,
            "new_val_empty_pred_pct": None if new_m["empty_pred_frac_mean"] is None else round(new_m["empty_pred_frac_mean"] * 100, 3),
            "score": round(score, 5), "lr": lr_now, "sec": round(time.time() - t_ep, 2), "best": improved,
        }
        history.append(rec)
        Path(args.history).write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{epoch:02d}/{args.epochs}] tr={tr_loss:.4f} oldVal={old_dice:.4f} newVal={new_dice:.4f} "
              f"newPos={rec['new_val_pos_dice']} oldPos={rec['old_val_pos_dice']} "
              f"newEmpty%={rec['new_val_empty_pred_pct']} score={score:.4f} lr={lr_now:.2e} {rec['sec']}s "
              f"{'*' if improved else ''}", flush=True)
        if bad >= args.patience:
            print(f"Early stopping: нет улучшений {args.patience} эпох. Лучшая эпоха: {best_epoch}", flush=True)
            break

    print(f"\nBest combined val Dice: {best_score:.4f} (epoch {best_epoch}) -> {out_model}", flush=True)
    model.load_state_dict(torch.load(out_model, map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()

    sets = {
        "old_val": old_val_idx, "old_test": old_test_idx,
        "new_val": new_val_idx, "new_test": new_test_idx,
        "new_all": [off + i for i in range(len(order))],
    }
    probs_raw = {}; probs_tta = {}; metrics = {}
    for name, idxs in sets.items():
        for i, p in predict_probs(model, images, masks, idxs, device, args.batch_size, tta=False):
            probs_raw[i] = p
        for i, p in predict_probs(model, images, masks, idxs, device, args.batch_size, tta=True):
            probs_tta[i] = p
        metrics[name] = {
            "raw_0.50": summarize(build_rows(probs_raw, masks, idxs, 0.50, False)),
            "tta_0.50": summarize(build_rows(probs_tta, masks, idxs, 0.50, False)),
            "tta_adaptive": summarize(build_rows(probs_tta, masks, idxs, None, True)),
        }
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== FINAL METRICS ({S}x{S}, 256-стиль расчёта внутри {S}) ===", flush=True)
    for name in ("old_val", "old_test", "new_val", "new_test", "new_all"):
        print_metrics(name, metrics)
    print("Metrics saved:", args.metrics, flush=True)


if __name__ == "__main__":
    main()

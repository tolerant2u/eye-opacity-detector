# -*- coding: utf-8 -*-
"""Дообучение (fine-tune) ResNet18 U-Net на старых данных + новых ручных масках.

Схема:
- старый train/val/test — из data/splits.json (275/58/60, группы дубликатов не разорваны);
- новые 120 обезличенных снимков — из рабочей папки, разбиение finetune_splits.json:
  new_train 64 / new_val 16 / new_test 40 (пациенты уникальны; S0050/S0111 в test);
- старт с models/unet_corneal_opacity.pt; новые train-снимки повторяются new_repeat раз
  за эпоху, чтобы балансировать старый и новый домены;
- лучшая модель выбирается по средней val Dice (old val + new val);
- сохраняется в отдельный файл (основная модель не перезаписывается).

Запуск:
    .venv\\Scripts\\python.exe scripts\\finetune_unet.py
"""
import argparse
import os
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))
from train_unet import (  # noqa: E402
    ResNet18UNet, DiceBCELoss, load_split, load_arrays, seed_everything,
    get_device, train_epoch, evaluate_val, predict_probs, build_rows, summarize,
    IMG_SIZE, MASKS_DIR,
)


def load_new_arrays(work_dir: Path, stems):
    n = len(stems)
    images = np.zeros((n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    masks = np.zeros((n, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    missing_manual = 0
    for i, s in enumerate(stems):
        ip = work_dir / "images" / (s + ".jpg")
        mp = work_dir / "masks_manual" / (s + ".png")
        if not mp.exists():
            mp = work_dir / "masks_auto" / (s + ".png")
            missing_manual += 1
        bgr = cv2.imread(str(ip))
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mk is None:
            raise RuntimeError(f"Не читается пара для {s}")
        bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(mk, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        images[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        masks[i] = (mk > 127).astype(np.uint8)
    return images, masks, missing_manual


def print_metrics(name, metrics):
    for tag in ("raw_0.50", "tta_0.50", "tta_adaptive"):
        m = metrics[name][tag]
        print(
            f"{name:8s} {tag:12s} n={m['n']:3d} Dice={m['dice_mean']:.3f} "
            f"posDice={m['dice_pos_mean']:.3f} IoU={m['iou_micro']:.3f} "
            f"P={m['precision_micro']:.3f} R={m['recall_micro']:.3f} "
            f"MAE%={m['mae_frac']*100:.2f} emptyFP={m['empty_fp_rate']} "
            f"emptyPred%={None if m['empty_pred_frac_mean'] is None else round(m['empty_pred_frac_mean']*100, 2)}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("CORNEA_WORK_DIR", str(ROOT / "data" / "cornea_work")))
    ap.add_argument("--init-model", default=str(ROOT / "models" / "unet_corneal_opacity.pt"))
    ap.add_argument("--out-model", default=str(ROOT / "models" / "unet_corneal_opacity_finetuned.pt"))
    ap.add_argument("--history", default=str(ROOT / "models" / "finetune_history.json"))
    ap.add_argument("--metrics", default=str(ROOT / "models" / "finetune_metrics.json"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--new-repeat", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--device", choices=["auto", "dml", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    seed_everything(args.seed)
    work = Path(args.work)
    device = get_device(args.device)
    print("Device:", device, flush=True)

    # ---- старые данные ----
    old_train, old_val, old_test = load_split()
    old_stems = old_train + old_val + old_test
    old_images, old_masks = load_arrays(old_stems)
    n_ot, n_ov, n_ote = len(old_train), len(old_val), len(old_test)
    old_train_idx = list(range(0, n_ot))
    old_val_idx = list(range(n_ot, n_ot + n_ov))
    old_test_idx = list(range(n_ot + n_ov, len(old_stems)))

    # ---- новые данные ----
    sp = json.loads((work / "finetune_splits.json").read_text(encoding="utf-8"))
    new_train, new_val, new_test = sp["new_train"], sp["new_val"], sp["new_test"]
    order = new_train + new_val + new_test
    new_images, new_masks, missing_manual = load_new_arrays(work, order)
    off = len(old_stems)
    new_train_idx = list(range(off, off + len(new_train)))
    new_val_idx = list(range(off + len(new_train), off + len(new_train) + len(new_val)))
    new_test_idx = list(range(off + len(new_train) + len(new_val), off + len(order)))
    print(f"Old: {n_ot}/{n_ov}/{n_ote}; New: {len(new_train)}/{len(new_val)}/{len(new_test)} "
          f"(fallback empty masks: {missing_manual})", flush=True)

    images = np.concatenate([old_images, new_images], axis=0)
    masks = np.concatenate([old_masks, new_masks], axis=0)
    train_order = old_train_idx + new_train_idx * args.new_repeat
    print(f"Train samples per epoch: old={len(old_train_idx)} new={len(new_train_idx) * args.new_repeat}", flush=True)

    # ---- модель ----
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
    print(f"Fine-tune: epochs={args.epochs}, lr={args.lr}, new_repeat={args.new_repeat}", flush=True)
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
            state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(state_cpu, out_model)
        else:
            bad += 1
        rec = {
            "epoch": epoch, "train_loss": round(tr_loss, 5),
            "old_val_dice": round(old_dice, 5), "new_val_dice": round(new_dice, 5),
            "old_val_pos_dice": round(old_m["dice_pos_mean"], 5) if old_m["dice_pos_mean"] is not None else None,
            "new_val_pos_dice": round(new_m["dice_pos_mean"], 5) if new_m["dice_pos_mean"] is not None else None,
            "new_val_empty_pred_pct": None if new_m["empty_pred_frac_mean"] is None else round(new_m["empty_pred_frac_mean"] * 100, 3),
            "score": round(score, 5), "lr": lr_now, "sec": round(time.time() - t_ep, 2), "best": improved,
        }
        history.append(rec)
        Path(args.history).write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{epoch:02d}/{args.epochs}] tr={tr_loss:.4f} oldVal={old_dice:.4f} newVal={new_dice:.4f} "
            f"newPos={rec['new_val_pos_dice']} newEmpty%={rec['new_val_empty_pred_pct']} "
            f"score={score:.4f} lr={lr_now:.2e} {rec['sec']}s {'*' if improved else ''}",
            flush=True,
        )
        if bad >= args.patience:
            print(f"Early stopping: нет улучшений {args.patience} эпох. Лучшая эпоха: {best_epoch}", flush=True)
            break

    print(f"\nBest combined val Dice: {best_score:.4f} (epoch {best_epoch}) -> {out_model}", flush=True)

    # ---- финальная оценка лучшей модели (256x256, как в train_unet) ----
    model.load_state_dict(torch.load(out_model, map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()

    sets = {
        "old_val": old_val_idx, "old_test": old_test_idx,
        "new_val": new_val_idx, "new_test": new_test_idx,
        "new_all": [off + i for i in range(len(order))],
    }
    probs_raw = {}; probs_tta = {}
    metrics = {}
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
    print("\n=== FINAL METRICS (best finetuned checkpoint, 256x256) ===", flush=True)
    for name in ("old_val", "old_test", "new_val", "new_test", "new_all"):
        print_metrics(name, metrics)
    print("Metrics saved:", args.metrics, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Оценка модели сегментации на фиксированном сплите data/splits.json.

Пример:
    .venv\\Scripts\\python.exe scripts\\evaluate_unet.py --model models\\unet_corneal_opacity.pt
    .venv\\Scripts\\python.exe scripts\\evaluate_unet.py --model models\\unet_corneal_opacity_old_unet.pt --arch old
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_unet import (  # noqa: E402
    ROOT, ResNet18UNet, load_split, load_arrays, predict_probs,
    build_rows, summarize, make_batch, evaluate_val, DiceBCELoss,
)


# ===== Старая U-Net (для сравнения со старым чекпоинтом) =====
class _DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class OldUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        self.down1 = _DoubleConv(in_ch, base); self.pool1 = nn.MaxPool2d(2)
        self.down2 = _DoubleConv(base, base * 2); self.pool2 = nn.MaxPool2d(2)
        self.down3 = _DoubleConv(base * 2, base * 4); self.pool3 = nn.MaxPool2d(2)
        self.down4 = _DoubleConv(base * 4, base * 8); self.pool4 = nn.MaxPool2d(2)
        self.mid = _DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2); self.conv4 = _DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2); self.conv3 = _DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2); self.conv2 = _DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2); self.conv1 = _DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        d4 = self.down4(self.pool3(d3))
        mid = self.mid(self.pool4(d4))
        u4 = self.conv4(torch.cat([self.up4(mid), d4], dim=1))
        u3 = self.conv3(torch.cat([self.up3(u4), d3], dim=1))
        u2 = self.conv2(torch.cat([self.up2(u3), d2], dim=1))
        u1 = self.conv1(torch.cat([self.up1(u2), d1], dim=1))
        return self.out(u1)


def get_device(choice="auto"):
    if choice == "cpu":
        return torch.device("cpu")
    try:
        import torch_directml
        if torch_directml.device_count() > 0:
            return torch_directml.device()
    except Exception:
        pass
    return torch.device("cpu")


def subgroup_stats(rows, masks, idxs):
    bins = [
        ("empty", lambda f: f == 0),
        ("0-3%", lambda f: 0 < f <= 0.03),
        ("3-10%", lambda f: 0.03 < f <= 0.10),
        ("10-20%", lambda f: 0.10 < f <= 0.20),
        (">20%", lambda f: f > 0.20),
    ]
    out = {}
    for name, fn in bins:
        sub = [r for r in rows if fn(r["gt_frac"])]
        if not sub:
            continue
        out[name] = {
            "n": len(sub),
            "dice": float(np.mean([r["dice"] for r in sub])),
            "gt_pct": float(np.mean([r["gt_frac"] * 100 for r in sub])),
            "pred_pct": float(np.mean([r["pred_frac"] * 100 for r in sub])),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "unet_corneal_opacity.pt"))
    ap.add_argument("--arch", choices=["resnet18", "old"], default="resnet18")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--save-json", default="")
    args = ap.parse_args()

    device = get_device(args.device)
    print("Device:", device)
    train_stems, val_stems, test_stems = load_split()
    all_stems = train_stems + val_stems + test_stems
    images, masks = load_arrays(all_stems)
    n_tr, n_va = len(train_stems), len(val_stems)
    idxs = {
        "train": list(range(0, n_tr)),
        "val": list(range(n_tr, n_tr + n_va)),
        "test": list(range(n_tr + n_va, len(all_stems))),
    }

    model = ResNet18UNet(encoder_weights=None) if args.arch == "resnet18" else OldUNet()
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print("Loaded:", args.model)

    out = {}
    probs_tta = {}
    for name, ids in idxs.items():
        probs_raw = {i: p for i, p in predict_probs(model, images, masks, ids, device, args.batch_size, tta=False)}
        for i, p in predict_probs(model, images, masks, ids, device, args.batch_size, tta=True):
            probs_tta[i] = p
        rows_raw = build_rows(probs_raw, masks, ids, 0.50, False)
        rows_tta50 = build_rows(probs_tta, masks, ids, 0.50, False)
        rows_tta_ad = build_rows(probs_tta, masks, ids, None, True)
        out[name] = {
            "raw_0.50": summarize(rows_raw),
            "tta_0.50": summarize(rows_tta50),
            "tta_adaptive": {**summarize(rows_tta_ad), "by_gt_frac": subgroup_stats(rows_tta_ad, masks, ids)},
            "rows_tta_adaptive": [
                {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in r.items()}
                for r in sorted(rows_tta_ad, key=lambda r: r["dice"])
            ],
        }
        for tag in ("raw_0.50", "tta_0.50", "tta_adaptive"):
            m = out[name][tag]
            print(
                f"{name:5s} {tag:12s} n={m['n']:3d} Dice={m['dice_mean']:.3f} "
                f"posDice={m['dice_pos_mean']:.3f} IoU={m['iou_micro']:.3f} "
                f"P={m['precision_micro']:.3f} R={m['recall_micro']:.3f} "
                f"MAE%={m['mae_frac']*100:.2f} emptyFP={m['empty_fp_rate']} "
                f"emptyPred%={None if m['empty_pred_frac_mean'] is None else round(m['empty_pred_frac_mean']*100, 2)}"
            )
        print("  by GT fraction (TTA adaptive):")
        for k, v in out[name]["tta_adaptive"]["by_gt_frac"].items():
            print(f"    {k:6s} n={v['n']:3d} Dice={v['dice']:.3f} GT%={v['gt_pct']:.2f} pred%={v['pred_pct']:.2f}")

    # Подбор порога на val (TTA), отчёт на test
    if args.arch == "resnet18":
        print("\nThreshold sweep (TTA probs):")
        sweep = {}
        for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            line = []
            for name in ("val", "test"):
                rows = build_rows(probs_tta, masks, idxs[name], thr, False)
                m = summarize(rows)
                sweep.setdefault(name, {})[str(thr)] = m
                line.append(f"{name}: Dice={m['dice_mean']:.3f} pos={m['dice_pos_mean']:.3f} empty%={m['empty_pred_frac_mean']*100:.2f}")
            print(f"  thr={thr:.2f} " + " | ".join(line))
        out["threshold_sweep"] = sweep

    if args.save_json:
        Path(args.save_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Saved:", args.save_json)


if __name__ == "__main__":
    main()

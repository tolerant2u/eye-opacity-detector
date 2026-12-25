# -*- coding: utf-8 -*-
"""Подготовить СЛЕДУЮЩУЮ партию обезличенных снимков из той же локальной базы.

Отличия от первой выборки:
- берутся только пациенты, НЕ использованные в предыдущей партии;
- исключаются снимки с лицом (YuNet), почти-дубликаты предыдущей партии и старых данных;
- номера продолжаются (по умолчанию S0121...), псевдонимы пациентов — с той же солью;
- сразу сохраняются: контактные листы + миниатюры для просмотра и полноразмерные
  обезличенные копии в рабочую папку (для редактора масок).

Всё локально; исходная база только читается; имена/пути пациентов не сохраняются.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_anonymized_sample import (  # noqa: E402
    DEFAULT_FACE_MODEL, IMG_EXTS, find_image_files, read_header, open_rgb_stripped,
    make_face_detector, has_face, dhash_rgb, hamming, build_contact_sheets,
)


def gid_from_salt(salt: str, group_name: str) -> str:
    return "P" + hashlib.sha256((salt + "|" + group_name).encode("utf-8")).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.environ.get("EYE_DB_PATH", ""))
    ap.add_argument("--prev-review", required=True, help="папка review предыдущей партии (.anon_salt)")
    ap.add_argument("--prev-work", required=True, help="рабочая папка предыдущей партии (index_full.csv, images)")
    ap.add_argument("--out-review", required=True)
    ap.add_argument("--out-work", required=True)
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--per-group", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--start-index", type=int, default=121, help="первый номер новых ID (S0121...)")
    ap.add_argument("--min-side", type=int, default=300)
    ap.add_argument("--dedup-hamming", type=int, default=4)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--face-model", default=str(DEFAULT_FACE_MODEL))
    args = ap.parse_args()

    if not args.source or not os.path.isdir(args.source):
        raise SystemExit("Не найден источник (--source / EYE_DB_PATH)")
    source = Path(args.source)
    prev_review = Path(args.prev_review)
    prev_work = Path(args.prev_work)
    out_review = Path(args.out_review)
    out_work = Path(args.out_work)
    for d in (out_review, out_work):
        if d.exists() and any(d.iterdir()):
            raise SystemExit("Папка вывода уже существует и не пуста. Укажите новую.")
    out_review.mkdir(parents=True, exist_ok=True)
    (out_review / "thumbs").mkdir(exist_ok=True)
    out_work.mkdir(parents=True, exist_ok=True)
    (out_work / "images").mkdir(exist_ok=True)

    salt = (prev_review / ".anon_salt").read_text(encoding="utf-8").strip()
    (out_review / ".anon_salt").write_text(salt, encoding="utf-8")

    used_groups = set()
    with open(prev_work / "index_full.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            used_groups.add(row["patient_group"])
    prev_groups_count = len(used_groups)

    # эталонные dHash: предыдущая партия + старые данные проекта (без утечек)
    ref_hashes = []
    prev_images_dir = prev_work / "images"
    for p in sorted(prev_images_dir.glob("*.jpg")):
        try:
            ref_hashes.append(dhash_rgb(open_rgb_stripped(p)))
        except Exception:
            pass
    old_dir = ROOT / "data" / "images_all"
    old_hashes = 0
    if old_dir.is_dir():
        for p in sorted(old_dir.iterdir()):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            try:
                im = open_rgb_stripped(p)
                ref_hashes.append(dhash_rgb(im))
                old_hashes += 1
            except Exception:
                pass

    t0 = time.time()
    raw = find_image_files(source)
    groups = defaultdict(list)
    for group_name, path in raw:
        if gid_from_salt(salt, group_name) in used_groups:
            continue
        groups[group_name].append(path)
    group_names = sorted(groups.keys())
    rng = random.Random(args.seed)
    rng.shuffle(group_names)
    for g in group_names:
        groups[g].sort(key=lambda p: p.name)
        rng.shuffle(groups[g])

    detector = make_face_detector(Path(args.face_model))
    accepted_hashes = list(ref_hashes)
    rows_review, rows_work, thumbs, anon_ids = [], [], [], []
    skipped_face = skipped_dup = skipped_read = skipped_small = skipped_mode = 0
    processed = 0
    n_acc = 0
    for round_idx in range(max(1, args.per_group)):
        for g in group_names:
            if n_acc >= args.count:
                break
            if round_idx >= len(groups[g]):
                continue
            path = groups[g][round_idx]
            header = read_header(path)
            if header is None:
                skipped_read += 1
                continue
            w, h, mode = header
            if min(w, h) < args.min_side:
                skipped_small += 1
                continue
            if mode in ("P", "L", "1", "CMYK", "I;16", "I"):
                skipped_mode += 1
                continue
            processed += 1
            try:
                im = open_rgb_stripped(path)
            except Exception:
                skipped_read += 1
                continue
            if has_face(im, detector):
                skipped_face += 1
                im.close()
                continue
            dh = dhash_rgb(im)
            if any(hamming(dh, prev) <= args.dedup_hamming for prev in accepted_hashes):
                skipped_dup += 1
                im.close()
                continue
            accepted_hashes.append(dh)
            n_acc += 1
            aid = f"S{args.start_index + n_acc - 1:04d}"
            gid = gid_from_salt(salt, g)
            w, h = im.size
            anon_ids.append(aid)
            thumb = im.copy()
            thumb.thumbnail((340, 240))
            thumbs.append(thumb)
            thumb.save(out_review / "thumbs" / f"{aid}.jpg", "JPEG", quality=90, optimize=True)
            im.save(out_work / "images" / f"{aid}.jpg", "JPEG", quality=args.quality, optimize=True)
            im.close()
            rows_review.append({"sample_id": aid, "patient_group": gid, "width": w, "height": h})
            rows_work.append({"sample_id": aid, "patient_group": gid, "width": w, "height": h,
                              "file": f"images/{aid}.jpg"})
        if n_acc >= args.count:
            break
    if n_acc < args.count:
        raise RuntimeError(f"Удалось набрать только {n_acc} снимков из {args.count}; "
                           "уменьшите --count или разрешите повтор групп.")

    sheet_paths, placement = build_contact_sheets(thumbs, anon_ids, out_review)
    for r in rows_review:
        sname, pos = placement[r["sample_id"]]
        r["review_sheet"] = sname
        r["position_on_sheet"] = pos
    with open(out_review / "index.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["sample_id", "patient_group", "width", "height",
                                           "review_sheet", "position_on_sheet"])
        wr.writeheader(); wr.writerows(rows_review)
    with open(out_review / "labels_template.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["sample_id", "is_cornea", "grade", "eye", "comment"])
        for aid in anon_ids:
            wr.writerow([aid, "", "", "", ""])
    with open(out_work / "index_full.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["sample_id", "patient_group", "width", "height", "file"])
        wr.writeheader(); wr.writerows(rows_work)

    ids_range = f"{anon_ids[0]}..{anon_ids[-1]}"
    (out_review / "README.txt").write_text(
        f"ОБЕЗЛИЧЕННАЯ ВЫБОРКА — ПАРТИЯ 2 ({ids_range})\n\n"
        f"Снимков: {len(anon_ids)}; пациентов (псевдонимы): {len({r['patient_group'] for r in rows_review})}.\n"
        "Лица исключены автоматически (YuNet), почти-дубликаты первой партии и старых данных исключены.\n"
        "review_sheets\\ — контактные листы; thumbs\\ — миниатюры; labels_template.csv — шаблон отметок врача.\n"
        "Полноразмерные копии — в рабочей папке (out_work), нужны для редактора масок.\n"
        "ВАЖНО: только локально, не отправлять в сеть/мессенджеры.\n",
        encoding="utf-8")

    cmd = (
        "@echo off\r\n"
        f'cd /d "{ROOT}"\r\n'
        f'"{ROOT}\\.venv\\Scripts\\python.exe" "{ROOT}\\scripts\\mask_editor.py" '
        f'--images "{out_work / "images"}" --auto "{out_work / "masks_auto"}" '
        f'--out "{out_work / "masks_manual"}" --start {anon_ids[0]}\r\n'
        "echo.\r\necho Editor finished. Press any key to close...\r\npause >nul\r\n"
    )
    (out_work / "run_mask_editor.cmd").write_text(cmd, encoding="utf-8")
    (out_work / "README.txt").write_text(
        f"РАБОЧАЯ ПАПКА ПАРТИИ 2 ({ids_range})\n\n"
        "images\\ — полноразмерные обезличенные снимки (RGB JPEG q95, без EXIF).\n"
        "masks_auto\\ — черновые классические автомаски (запускаются отдельно mask_script.py).\n"
        "masks_manual\\ — сюда редактор сохраняет исправленные маски.\n"
        "run_mask_editor.cmd — запуск редактора двойным кликом.\n"
        "ВАЖНО: производные медицинских данных; только локально, никуда не отправлять.\n",
        encoding="utf-8")

    stats = {
        "prev_groups_used": prev_groups_count,
        "unused_groups_available": len(group_names),
        "reference_hashes": {"prev_batch": len(ref_hashes) - old_hashes, "old_dataset": old_hashes},
        "processed_candidates": processed,
        "accepted": n_acc,
        "ids": ids_range,
        "groups_used": len({r["patient_group"] for r in rows_review}),
        "skipped_face": skipped_face,
        "skipped_duplicates": skipped_dup,
        "skipped_small": skipped_small,
        "skipped_mode": skipped_mode,
        "skipped_read": skipped_read,
        "contact_sheets": len(sheet_paths),
        "seconds": round(time.time() - t0, 2),
    }
    (out_review / "export_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_work / "batch_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Готово:", {k: v for k, v in stats.items() if k not in ("reference_hashes",)})


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Материализовать полноразмерные ОБЕЗЛИЧЕННЫЕ копии снимков из выборки.

Повторяет ту же детерминированную выборку, что и prepare_anonymized_sample.py,
и сохраняет полноразмерные снимки под теми же номерами S0001...:
- без имён, путей и EXIF (перекодирование в RGB JPEG);
- только локально, в указанную папку --out;
- исходная база только читается.

Пример:
    $env:EYE_DB_PATH = "C:\\path\\to\\patient_db"
    .venv\\Scripts\\python.exe scripts\\materialize_anonymized.py ^
        --review "C:\\path\\to\\cornea_anonymized_review" ^
        --out    "C:\\path\\to\\cornea_anonymized_work"
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_anonymized_sample import (  # noqa: E402
    DEFAULT_FACE_MODEL, make_selection, open_rgb_stripped, make_face_detector,
    has_face, dhash_rgb, hamming,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.environ.get("EYE_DB_PATH", ""))
    ap.add_argument("--review", required=True, help="папка обезличенного просмотра (index.csv, .anon_salt)")
    ap.add_argument("--out", required=True, help="новая рабочая папка для полноразмерных копий")
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--per-group", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--min-side", type=int, default=300)
    ap.add_argument("--dedup-hamming", type=int, default=4)
    ap.add_argument("--face-model", default=str(DEFAULT_FACE_MODEL))
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--only-ids", default="", help="необязательно: S0001,S0002 — сохранить только их")
    args = ap.parse_args()

    if not args.source or not os.path.isdir(args.source):
        raise SystemExit("Не найден источник (--source / EYE_DB_PATH)")
    source = Path(args.source)
    review = Path(args.review)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Папка вывода уже существует и не пуста. Укажите новую.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)

    # ожидаемые id и псевдонимы групп из index.csv
    expected = {}
    with open(review / "index.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            expected[row["sample_id"]] = row["patient_group"]
    if not expected:
        raise SystemExit("index.csv пуст или не найден")
    wanted = set(x.strip() for x in args.only_ids.split(",") if x.strip()) or set(expected)
    wanted &= set(expected)
    salt = (review / ".anon_salt").read_text(encoding="utf-8").strip()

    pool_count = max(args.count * 3, args.count + 50)
    selected, stats = make_selection(source, args.count, args.per_group, args.seed,
                                     args.min_side, pool_count=pool_count)
    detector = make_face_detector(Path(args.face_model))
    accepted_hashes = []
    rows = []
    skipped_faces = skipped_dups = skipped_read = 0
    t0 = time.time()
    n_acc = 0
    for cand in selected:
        if n_acc >= args.count:
            break
        try:
            im = open_rgb_stripped(cand["path"])
        except Exception:
            skipped_read += 1
            continue
        if has_face(im, detector):
            skipped_faces += 1
            continue
        h = dhash_rgb(im)
        if any(hamming(h, prev) <= args.dedup_hamming for prev in accepted_hashes):
            skipped_dups += 1
            continue
        accepted_hashes.append(h)
        n_acc += 1
        aid = f"S{n_acc:04d}"
        gid = "P" + hashlib.sha256((salt + "|" + cand["group"]).encode("utf-8")).hexdigest()[:10]
        if expected.get(aid) != gid:
            raise RuntimeError("Нарушено соответствие выборки (изменилась база или параметры). "
                               "Повторная материализация остановлена.")
        if aid in wanted:
            w, h_ = im.size
            im.save(out / "images" / f"{aid}.jpg", "JPEG", quality=args.quality, optimize=True)
            rows.append({"sample_id": aid, "patient_group": gid, "width": w, "height": h_,
                         "file": f"images/{aid}.jpg"})
        im.close()

    if n_acc != len(expected):
        raise RuntimeError(f"Получено {n_acc} снимков вместо {len(expected)}")
    with open(out / "index_full.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "patient_group", "width", "height", "file"])
        writer.writeheader()
        writer.writerows(rows)
    st = {
        "accepted_total": n_acc, "saved_full": len(rows), "skipped_faces": skipped_faces,
        "skipped_duplicates": skipped_dups, "skipped_read_errors": skipped_read,
        "seconds": round(time.time() - t0, 2),
    }
    (out / "materialize_stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Готово:", st)
    print("Папка:", out)


if __name__ == "__main__":
    main()

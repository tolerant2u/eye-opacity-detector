# -*- coding: utf-8 -*-
"""Подготовка обезличенной выборки снимков из локальной базы пациентов.

ВАЖНО:
- скрипт читает базу ТОЛЬКО локально и никогда не передаёт данные в сеть;
- исходные файлы не изменяются;
- в выходные файлы не попадают имена пациентов, исходные пути и EXIF;
- по умолчанию (без --export) выполняется только сухой прогон без записи данных;
- с --export создаются только обезличенные миниатюры, контактные листы
  для врача и шаблон разметки. Полноразмерные копии не сохраняются.

Пример запуска (PowerShell):
    $env:EYE_DB_PATH = "C:\\path\\to\\patient_db"
    .venv\\Scripts\\python.exe scripts\\prepare_anonymized_sample.py --out "C:\\path\\to\\anon_review" --count 120 --export

После просмотра врач (или вы) заполняет labels_template.csv:
    is_cornea: да / нет
    grade: норма / умеренное / выраженное
    eye: OD / OS / OU (если известно)
    comment: свободный комментарий
"""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_FACE_MODEL = Path(__file__).resolve().parents[1] / "models" / "face_detection_yunet_2023mar.onnx"
SKIP_MODE = {"P", "L", "1", "CMYK", "I;16", "I"}
SHEET_COLS = 4
SHEET_ROWS = 5
THUMB_BOX = (340, 240)
TILE_W = 360
TILE_H = 290
PHI_SAFE_DUMMY = True  # напоминание: не логировать имена файлов


def log(msg: str):
    print(msg, flush=True)


def find_image_files(source: Path):
    """Вернуть список (group_name, path) для всех подходящих изображений.

    Имена групп и путей используются только в памяти и никогда не выводятся.
    """
    items = []
    top_dirs = sorted([p for p in source.iterdir() if p.is_dir()], key=lambda p: p.name)
    for top in top_dirs:
        for dirpath, _dirnames, filenames in os.walk(top):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext not in IMG_EXTS:
                    continue
                items.append((top.name, Path(dirpath) / fn))
    return items


def read_header(path: Path):
    """Безопасно прочитать только размер и режим изображения."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            mode = im.mode
        return w, h, mode
    except Exception:
        return None


def open_rgb_stripped(path: Path):
    """Открыть изображение, развернуть по EXIF-ориентации и вернуть RGB-копию
    без метаданных (EXIF/IPTC/ICC/комментарии не переносятся)."""
    with Image.open(path) as im:
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        return im.convert("RGB")


def make_face_detector(model_path: Path):
    """Локальный детектор лиц YuNet (ONNX, OpenCV). Работает офлайн."""
    if not model_path.exists():
        raise FileNotFoundError(
            "Не найден ONNX-детектор лиц. Ожидается models/face_detection_yunet_2023mar.onnx")
    return cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.6, 0.3, 5000)


def has_face(im_rgb: Image.Image, detector, max_side: int = 1024, score_thr: float = 0.65) -> bool:
    """Есть ли на снимке лицо (в т.ч. крупное/частичное в кадре)."""
    w, h = im_rgb.size
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        im_small = im_rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                                 Image.Resampling.BILINEAR)
    else:
        im_small = im_rgb
    bgr = cv2.cvtColor(np.asarray(im_small), cv2.COLOR_RGB2BGR)
    hh, ww = bgr.shape[:2]
    try:
        detector.setInputSize((ww, hh))
        ok, faces = detector.detect(bgr)
    except Exception:
        return False
    if not ok or faces is None:
        return False
    for f in faces:
        if len(f) >= 15 and float(f[-1]) >= score_thr:
            return True
    return False


def dhash_rgb(im: Image.Image, size=8) -> int:
    g = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = g.tobytes()
    bits = 0
    for y in range(size):
        row = y * (size + 1)
        for x in range(size):
            bits = (bits << 1) | (1 if px[row + x] > px[row + x + 1] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def make_selection(source: Path, count: int, per_group: int, seed: int, min_side: int,
                   pool_count=None):
    """Детерминированно выбрать кандидатов: равномерно по папкам пациентов.

    count — сколько показать/итоговый размер; pool_count — сколько кандидатов
    набрать с запасом (часть отсеется детектором лиц/дубликатами).
    """
    if pool_count is None:
        pool_count = count
    rng = random.Random(seed)
    t0 = time.time()
    raw = find_image_files(source)
    groups = defaultdict(list)
    skipped_small = 0
    skipped_mode = 0
    eligible = 0
    for group_name, path in raw:
        header = read_header(path)
        if header is None:
            continue
        w, h, mode = header
        if min(w, h) < min_side:
            skipped_small += 1
            continue
        if mode in SKIP_MODE:
            skipped_mode += 1
            continue
        eligible += 1
        groups[group_name].append((path, w, h))
    group_names = sorted(groups.keys())
    rng.shuffle(group_names)
    for g in group_names:
        groups[g].sort(key=lambda x: x[0].name)
        rng.shuffle(groups[g])

    selected = []
    used_ids = set()
    # раунды: по одному снимку из каждой папки, затем второй и т.д.
    for round_idx in range(max(1, per_group)):
        for g in group_names:
            if len(selected) >= pool_count:
                break
            if round_idx < len(groups[g]):
                path, w, h = groups[g][round_idx]
                if path in used_ids:
                    continue
                used_ids.add(path)
                selected.append({"group": g, "path": path, "w": w, "h": h})
        if len(selected) >= pool_count:
            break

    stats = {
        "raw_image_files": len(raw),
        "eligible_images": eligible,
        "skipped_small": skipped_small,
        "skipped_mode": skipped_mode,
        "groups_total_with_images": len(groups),
        "requested": count,
        "pool_selected": len(selected),
        "groups_used_in_pool": len({x["group"] for x in selected}),
        "scan_seconds": round(time.time() - t0, 2),
    }
    return selected, stats


def make_font(size: int, bold: bool = True):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_contact_sheets(thumbs, anon_ids, out_dir: Path, font_path=None):
    """Собрать контактные листы из миниатюр (без имён пациентов)."""
    sheets_dir = out_dir / "review_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = SHEET_COLS * SHEET_ROWS
    margin = 14
    label_h = 26
    sheet_w = margin + SHEET_COLS * (TILE_W + margin)
    sheet_h = margin + SHEET_ROWS * (TILE_H + label_h + margin)
    font = make_font(20, bold=True)
    font_small = make_font(14, bold=False)
    border_color = (215, 223, 232)
    text_color = (31, 41, 55)
    sheet_paths = []
    placement = {}
    for sheet_idx in range(0, len(thumbs), per_sheet):
        sheet = Image.new("RGB", (sheet_w, sheet_h), (244, 247, 250))
        draw = ImageDraw.Draw(sheet)
        chunk = thumbs[sheet_idx:sheet_idx + per_sheet]
        sheet_name = f"sheet_{sheet_idx // per_sheet + 1:02d}.jpg"
        sheet_paths.append(sheet_name)
        for j, thumb in enumerate(chunk):
            r, c = divmod(j, SHEET_COLS)
            x0 = margin + c * (TILE_W + margin)
            y0 = margin + r * (TILE_H + label_h + margin)
            # карточка
            draw.rectangle([x0, y0, x0 + TILE_W, y0 + TILE_H + label_h], fill=(255, 255, 255), outline=border_color)
            tw, th = thumb.size
            ix = x0 + (TILE_W - tw) // 2
            iy = y0 + (TILE_H - th) // 2
            sheet.paste(thumb, (ix, iy))
            aid = anon_ids[sheet_idx + j]
            draw.text((x0 + 8, y0 + TILE_H + 2), aid, font=font, fill=text_color)
            draw.text((x0 + TILE_W - 110, y0 + TILE_H + 6),
                      f"#{sheet_idx // per_sheet + 1} / {j + 1}", font=font_small, fill=(100, 116, 139))
            placement[aid] = (sheet_name, r * SHEET_COLS + c + 1)
        sheet.save(sheets_dir / sheet_name, "JPEG", quality=90, optimize=True)
    return sheet_paths, placement


def export_sample(source: Path, out_dir: Path, count: int, per_group: int, seed: int,
                  min_side: int, dedup_hamming: int, face_model_path: Path,
                  skip_face_check: bool = False):
    """Создать обезличенные миниатюры, контактные листы, index.csv и шаблон разметки."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError("Папка вывода уже существует и не пуста. Укажите новую папку.")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "thumbs").mkdir(exist_ok=True)

    pool_count = max(count * 3, count + 50)
    selected, stats = make_selection(source, count, per_group, seed, min_side, pool_count=pool_count)
    detector = None if skip_face_check else make_face_detector(face_model_path)
    # Соль для псевдонимов групп храним только локально в папке вывода
    salt_path = out_dir / ".anon_salt"
    if salt_path.exists():
        salt = salt_path.read_text(encoding="utf-8").strip()
    else:
        salt = hashlib.sha256(os.urandom(32)).hexdigest()
        salt_path.write_text(salt, encoding="utf-8")

    accepted = []
    accepted_hashes = []
    skipped_dups = 0
    skipped_read = 0
    skipped_faces = 0
    t0 = time.time()
    for cand in selected:
        try:
            im = open_rgb_stripped(cand["path"])
        except Exception:
            skipped_read += 1
            continue
        if detector is not None and has_face(im, detector):
            skipped_faces += 1
            continue
        h = dhash_rgb(im)
        if any(hamming(h, prev) <= dedup_hamming for prev in accepted_hashes):
            skipped_dups += 1
            continue
        accepted_hashes.append(h)
        accepted.append((cand, im))
        if len(accepted) >= count:
            break

    anon_ids = [f"S{i + 1:04d}" for i in range(len(accepted))]
    thumbs = []
    rows = []
    for aid, (cand, im) in zip(anon_ids, accepted):
        w, h = im.size
        thumb = im.copy()
        thumb.thumbnail(THUMB_BOX, Image.Resampling.LANCZOS)
        thumbs.append(thumb)
        # миниатюры пересохраняем заново — без EXIF и исходных метаданных
        thumb.save(out_dir / "thumbs" / f"{aid}.jpg", "JPEG", quality=90, optimize=True)
        gid = hashlib.sha256((salt + "|" + cand["group"]).encode("utf-8")).hexdigest()[:10]
        rows.append({"sample_id": aid, "patient_group": f"P{gid}", "width": w, "height": h})

    sheet_paths, placement = build_contact_sheets(thumbs, anon_ids, out_dir)
    for r in rows:
        sheet_name, pos = placement[r["sample_id"]]
        r["review_sheet"] = sheet_name
        r["position_on_sheet"] = pos

    with open(out_dir / "index.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "patient_group", "width", "height",
                                               "review_sheet", "position_on_sheet"])
        writer.writeheader()
        writer.writerows(rows)

    with open(out_dir / "labels_template.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["sample_id", "is_cornea", "grade", "eye", "comment"])
        for aid in anon_ids:
            writer.writerow([aid, "", "", "", ""])

    readme = f"""ОБЕЗЛИЧЕННАЯ ВЫБОРКА ДЛЯ ПРОСМОТРА ВРАЧОМ

Что внутри:
- review_sheets\\sheet_XX.jpg — контактные листы с миниатюрами, у каждого снимка только номер S0001...
- thumbs\\ — те же миниатюры по отдельности
- index.csv — служебные данные: номер, псевдоним группы пациента, размеры, лист
- labels_template.csv — шаблон для отметок врача

Как заполнять labels_template.csv (открыть в Excel / LibreOffice):
- is_cornea: да / нет  (снимок роговицы / переднего отрезка или нет)
- grade: норма / умеренное / выраженное  (если is_cornea = да; если не уверены — оставьте пустым)
- eye: OD / OS / OU  (если видно / известно; необязательно)
- comment: короткий комментарий (необязательно), без ФИО и лишних персональных данных

ВАЖНО:
- В файлах нет имён пациентов, исходных путей и EXIF.
- Снимки с обнаруженным лицом автоматически исключены (локальный детектор YuNet);
  если на листе всё же попалось лицо или не-роговица — отметьте is_cornea=нет.
- Папка предназначена только для локального просмотра на защищённом компьютере.
- Не отправляйте эти файлы через мессенджеры, почту или облачные сервисы.
- Полноразмерные исходные снимки в эту папку не копировались.
- После заполнения сохраните labels_template.csv и верните его для обработки.

Параметры выборки: seed={seed}, запрошено={count}, получено={len(accepted)}, папок_пациентов_использовано={len({r['patient_group'] for r in rows})}.
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")

    stats.update({
        "accepted": len(accepted),
        "skipped_faces": skipped_faces,
        "face_filter_enabled": not skip_face_check,
        "skipped_duplicates": skipped_dups,
        "skipped_read_errors": skipped_read,
        "groups_used_in_final": len({r["patient_group"] for r in rows}),
        "contact_sheets": len(sheet_paths),
        "export_seconds": round(time.time() - t0, 2),
    })
    (out_dir / "export_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log("Экспорт завершён.")
    log(f"  обезличенных миниатюр: {len(accepted)}")
    log(f"  папок пациентов (псевдонимы): {stats['groups_used_in_final']}")
    log(f"  контактных листов: {len(sheet_paths)}")
    log(f"  исключено снимков с лицом: {skipped_faces}")
    log(f"  пропущено дубликатов: {skipped_dups}, ошибок чтения: {skipped_read}")
    log(f"  папка вывода: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Обезличенная выборка снимков из локальной базы")
    ap.add_argument("--source", default=os.environ.get("EYE_DB_PATH", ""),
                    help="путь к базе (или переменная окружения EYE_DB_PATH)")
    ap.add_argument("--out", required=True, help="папка для обезличенных материалов")
    ap.add_argument("--count", type=int, default=120, help="сколько снимков выбрать")
    ap.add_argument("--per-group", type=int, default=1, help="максимум снимков из одной папки пациента")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--min-side", type=int, default=300)
    ap.add_argument("--dedup-hamming", type=int, default=4)
    ap.add_argument("--face-model", default=str(DEFAULT_FACE_MODEL),
                    help="путь к ONNX-модели детектора лиц YuNet")
    ap.add_argument("--no-face-filter", action="store_true",
                    help="отключить фильтр лиц (не рекомендуется)")
    ap.add_argument("--export", action="store_true", help="создать файлы (без флага — только сухой прогон)")
    args = ap.parse_args()

    if not args.source or not os.path.isdir(args.source):
        log("Ошибка: не найден источник. Укажите --source или переменную EYE_DB_PATH.")
        sys.exit(2)
    source = Path(args.source)
    out_dir = Path(args.out)

    if not args.export:
        selected, stats = make_selection(source, args.count, args.per_group, args.seed, args.min_side)
        stats["mode"] = "dry-run (файлы не создавались)"
        log("Сухой прогон (файлы не создаются):")
        for k, v in stats.items():
            log(f"  {k}: {v}")
        dims = Counter((x["w"], x["h"]) for x in selected)
        log("  top dimensions among selected: " + ", ".join(f"{w}x{h}:{n}" for (w, h), n in dims.most_common(8)))
        return

    export_sample(source, out_dir, args.count, args.per_group, args.seed, args.min_side,
                  args.dedup_hamming, Path(args.face_model), skip_face_check=args.no_face_filter)


if __name__ == "__main__":
    main()

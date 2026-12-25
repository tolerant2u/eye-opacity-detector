# -*- coding: utf-8 -*-
"""Редактор масок для обезличенных снимков (OpenCV).

Открывает снимки из --images, подхватывает черновую маску из --auto
(если есть) и сохраняет исправленную маску в --out.
В окне показываются три панели: Original | Mask (edit) | Overlay.

Управление:
  ЛКМ на Mask/Overlay — рисовать (помутнение)
  ПКМ на Mask/Overlay — стирать
  S — сохранить маску
  D / L / → — следующий снимок (несохранённое сохраняется автоматически)
  A / J / ← — предыдущий снимок
  + / = / ]  и  - / _ / [ — размер кисти
  C — очистить маску (начать с нуля)
  R — сбросить к автоматической маске
  O — вкл/выкл наложение красной маски
  X / Delete — исключить снимок из разметки (с подтверждением; переносится в _excluded)
  Q / Esc — выход

Запуск:
    .venv\\Scripts\\python.exe scripts\\mask_editor.py ^
        --images C:\\path\\anon\\images ^
        --auto   C:\\path\\anon\\masks_auto ^
        --out    C:\\path\\anon\\masks_manual
"""
import argparse
import ctypes
import datetime as _dt
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def confirm_dialog(text: str, title: str = "Подтверждение") -> bool:
    """Нативный диалог Да/Нет (поверх окна редактора)."""
    try:
        MB_YESNO = 0x4
        MB_ICONWARNING = 0x30
        MB_SETFOREGROUND = 0x10000
        MB_TOPMOST = 0x40000
        res = ctypes.windll.user32.MessageBoxW(
            None, text, title, MB_YESNO | MB_ICONWARNING | MB_SETFOREGROUND | MB_TOPMOST)
        return res == 6  # IDYES
    except Exception:
        return False
DEFAULT_BRUSH = 18
MIN_BRUSH = 2
MAX_BRUSH = 140
DRAW_FPS = 60
DISPLAY_HEADER_H = 36
OVERLAY_ALPHA = 0.45


def find_image(images_dir: Path, stem: str):
    for ext in IMG_EXTS:
        p = images_dir / (stem + ext)
        if p.exists():
            return p
    return None


class MaskEditor:
    def __init__(self, images_dir, auto_dir, out_dir, start=None, max_width=1500,
                 create_window=True, excluded_dir=None):
        self.images_dir = Path(images_dir)
        self.auto_dir = Path(auto_dir) if auto_dir else None
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.excluded_dir = Path(excluded_dir) if excluded_dir else (self.out_dir.parent / "_excluded")
        self.max_width = int(max_width)
        self.window_name = "Mask Editor: Original | Mask (edit) | Overlay"
        self.log_path = self.out_dir / "_editor_log.json"

        stems = []
        for f in self.images_dir.iterdir():
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                stems.append(f.stem)
        self.images = sorted(set(stems))
        if not self.images:
            raise RuntimeError("В папке --images нет снимков")
        self.idx = 0
        if start:
            if start in self.images:
                self.idx = self.images.index(start)
            else:
                print("Снимок --start не найден, начинаем с первого")
        self.total = len(self.images)

        self.brush = DEFAULT_BRUSH
        self.show_overlay = True
        self.drawing = False
        self.erasing = False
        self.last_pt = None          # координаты последней точки в полном разрешении
        self.last_pt_disp = None     # координаты последней точки в отображаемом масштабе
        self.scale = 1.0
        self.disp_w = 1
        self.disp_h = 1
        self.base_small = None       # кэш исходника в размере окна (не пересжимаем каждый кадр)
        self.mask_small = None       # кэш маски в размере окна (обновляется вместе с рисованием)
        self.last_draw = 0.0
        self.dirty = False
        self.cur_img = None
        self.cur_mask = None
        self.cur_auto = None
        self.cur_stem = None
        self.cur_auto_path = None
        self.cur_out_path = None
        self.cur_source = "empty"
        self.load_pair(self.idx)
        if create_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(self.window_name, self.on_mouse)
            self.redraw(force=True)

    # ---------- загрузка / сохранение ----------
    def _read_mask(self, path: Path, shape_hw):
        if path is None or not path.exists():
            return None
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return None
        if m.shape[:2] != shape_hw:
            m = cv2.resize(m, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
        return ((m > 127).astype(np.uint8)) * 255

    def load_pair(self, idx: int):
        self.idx = max(0, min(idx, self.total - 1))
        stem = self.images[self.idx]
        img_path = find_image(self.images_dir, stem)
        if img_path is None:
            raise FileNotFoundError(f"Нет изображения для {stem}")
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Не читается изображение {img_path}")
        hw = bgr.shape[:2]
        self.cur_stem = stem
        self.cur_img = bgr
        self.cur_auto_path = (self.auto_dir / (stem + ".png")) if self.auto_dir else None
        self.cur_out_path = self.out_dir / (stem + ".png")
        self.cur_auto = self._read_mask(self.cur_auto_path, hw)

        manual = self._read_mask(self.cur_out_path, hw)
        if manual is not None:
            self.cur_mask = manual.copy()
            self.cur_source = "manual"
        elif self.cur_auto is not None:
            self.cur_mask = self.cur_auto.copy()
            self.cur_source = "auto"
        else:
            self.cur_mask = np.zeros(hw, dtype=np.uint8)
            self.cur_source = "empty"
        self.dirty = False
        self.last_pt = None
        self.last_pt_disp = None

        # Кэшируем уменьшенные копии один раз при загрузке снимка:
        # перерисовка кадра теперь работает с ~0.5 Мп вместо 6 Мп x 3 панели.
        h, w = hw
        self.scale = min(1.0, self.max_width / float(3 * w))
        self.disp_w = max(1, int(round(w * self.scale)))
        self.disp_h = max(1, int(round(h * self.scale)))
        if self.scale < 1.0:
            self.base_small = cv2.resize(bgr, (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA)
        else:
            self.base_small = bgr.copy()
        self.mask_small = cv2.resize(self.cur_mask, (self.disp_w, self.disp_h),
                                     interpolation=cv2.INTER_NEAREST)
        print(f"Снимок {self.idx + 1}/{self.total}: {stem} (source={self.cur_source})", flush=True)

    def _sync_mask_small(self):
        self.mask_small = cv2.resize(self.cur_mask, (self.disp_w, self.disp_h),
                                     interpolation=cv2.INTER_NEAREST)

    def _update_log(self, stem: str, **fields):
        try:
            data = json.loads(self.log_path.read_text(encoding="utf-8")) if self.log_path.exists() else {}
        except Exception:
            data = {}
        rec = data.get(stem, {})
        rec.update(fields)
        data[stem] = rec
        try:
            self.log_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def save_mask(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(self.cur_out_path), self.cur_mask)
        if not ok:
            print("Не удалось сохранить маску!", flush=True)
            return
        self.dirty = False
        was = self.cur_source
        self.cur_source = "manual"
        self._update_log(
            self.cur_stem,
            saved=True,
            last_saved=_dt.datetime.now().isoformat(timespec="seconds"),
            source_before_save=was,
            mask_area_px=int(np.count_nonzero(self.cur_mask)),
            width=int(self.cur_mask.shape[1]),
            height=int(self.cur_mask.shape[0]),
        )
        print("Сохранено:", self.cur_stem, flush=True)

    def leave_current(self, reviewed=True):
        if self.dirty:
            self.save_mask()
        if reviewed and self.cur_stem:
            self._update_log(self.cur_stem, reviewed=True)

    # ---------- отображение ----------
    def _mask_overlay(self, bgr, mask):
        overlay = bgr.copy()
        overlay[mask > 127] = (0, 0, 255)
        return cv2.addWeighted(overlay, OVERLAY_ALPHA, bgr, 1.0 - OVERLAY_ALPHA, 0)

    def make_triptych(self):
        """Собрать кадр из уже уменьшенных копий — быстро даже для 6-Мп снимков."""
        base = self.base_small
        mask = self.mask_small
        original = base.copy()
        mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        overlay = base.copy()
        if self.show_overlay:
            overlay[mask > 127] = (0, 0, 255)
            overlay = cv2.addWeighted(overlay, OVERLAY_ALPHA, base, 1.0 - OVERLAY_ALPHA, 0)

        fs = 0.75 if self.disp_w >= 400 else 0.6
        cv2.putText(original, "Original", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(mask3, "Mask (edit)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(overlay, "Overlay" if self.show_overlay else "Overlay OFF",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), 2, cv2.LINE_AA)
        trip = np.hstack([original, mask3, overlay])

        header = np.zeros((DISPLAY_HEADER_H, 3 * self.disp_w, 3), dtype=np.uint8)
        status = "DIRTY" if self.dirty else "SAVED"
        cv2.putText(
            header,
            f"{self.cur_stem} | {self.idx + 1}/{self.total} | source={self.cur_source} | "
            f"brush~{self.brush}px | {status}",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )
        return np.vstack([header, trip])

    def redraw(self, force=False):
        import time
        now = time.time()
        if force or (now - self.last_draw >= 1.0 / DRAW_FPS):
            cv2.imshow(self.window_name, self.make_triptych())
            self.last_draw = now

    # ---------- мышь ----------
    def on_mouse(self, event, x, y, flags, param):
        if self.cur_img is None or self.cur_mask is None or self.mask_small is None:
            return
        # Координаты окна: верхняя строка — заголовок, далее 3 панели шириной disp_w
        if y < DISPLAY_HEADER_H or x < 0 or x >= 3 * self.disp_w:
            return
        y_img = int(y) - DISPLAY_HEADER_H
        if y_img < 0 or y_img >= self.disp_h:
            return
        col = int(x) // self.disp_w
        if col == 0:
            return  # левая колонка Original не редактируется
        x_img = int(x) - col * self.disp_w  # координата внутри панели (масштаб окна)

        h, w = self.cur_img.shape[:2]
        scale = max(self.scale, 1e-9)
        fx = int(round(x_img / scale))
        fy = int(round(y_img / scale))
        fx = max(0, min(w - 1, fx))
        fy = max(0, min(h - 1, fy))
        r_full = max(1, int(round(self.brush / scale)))
        thick_full = max(1, r_full * 2)
        thick_small = max(1, self.brush * 2)

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.erasing = False
            self.last_pt = (fx, fy)
            self.last_pt_disp = (x_img, y_img)
            cv2.circle(self.cur_mask, (fx, fy), r_full, 255, -1)
            cv2.circle(self.mask_small, (x_img, y_img), self.brush, 255, -1)
            self.dirty = True
            self.redraw(force=True)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.erasing = True
            self.drawing = False
            self.last_pt = (fx, fy)
            self.last_pt_disp = (x_img, y_img)
            cv2.circle(self.cur_mask, (fx, fy), r_full, 0, -1)
            cv2.circle(self.mask_small, (x_img, y_img), self.brush, 0, -1)
            self.dirty = True
            self.redraw(force=True)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.last_pt is not None and self.last_pt_disp is not None:
                val = 255 if self.drawing else 0 if self.erasing else None
                if val is not None:
                    cv2.line(self.cur_mask, self.last_pt, (fx, fy), val, thickness=thick_full)
                    cv2.line(self.mask_small, self.last_pt_disp, (x_img, y_img), val,
                             thickness=thick_small)
                    self.last_pt = (fx, fy)
                    self.last_pt_disp = (x_img, y_img)
                    self.dirty = True
                    self.redraw()
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.last_pt = None
            self.last_pt_disp = None
            self.redraw(force=True)
        elif event == cv2.EVENT_RBUTTONUP:
            self.erasing = False
            self.last_pt = None
            self.last_pt_disp = None
            self.redraw(force=True)

    # ---------- клавиши ----------
    def exclude_current(self):
        """Исключить текущий снимок из разметки (с подтверждением).

        Снимок и его маски НЕ удаляются безвозвратно, а переносятся в _excluded/<id>/
        рядом с рабочей папкой. Исходные данные в базе пациентов не затрагиваются.
        """
        if not self.images or self.cur_stem is None:
            return
        stem = self.cur_stem
        msg = (
            f"Исключить снимок {stem} из разметки?\n\n"
            "Он будет убран из списка редактора, а его файлы перемещены в папку _excluded.\n"
            "Исходные данные в базе пациентов не изменяются."
        )
        if not confirm_dialog(msg, "Исключить снимок?"):
            print("Исключение отменено.", flush=True)
            return
        target = self.excluded_dir / stem
        target.mkdir(parents=True, exist_ok=True)
        moved = []
        img_path = find_image(self.images_dir, stem)
        if img_path is not None and img_path.exists():
            try:
                shutil.move(str(img_path), str(target / img_path.name))
                moved.append("image")
            except Exception as e:
                print("Не удалось переместить изображение:", e, flush=True)
                return
        for kind, p in (("mask_auto", self.cur_auto_path), ("mask_manual", self.cur_out_path)):
            if p is not None and Path(p).exists():
                try:
                    # auto- и manual-маска имеют одинаковое имя, поэтому сохраняем их раздельно
                    shutil.move(str(p), str(target / f"{stem}_{kind}.png"))
                    moved.append(kind)
                except Exception as e:
                    print(f"Не удалось переместить {kind}:", e, flush=True)
        log_path = self.excluded_dir.parent / "_excluded_log.json"
        try:
            data = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
        except Exception:
            data = {}
        data[stem] = {
            "excluded_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "moved": moved,
            "source_before": self.cur_source,
        }
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self._update_log(stem, excluded=True, reviewed=True)

        # убираем из текущего списка и открываем следующий снимок
        if stem in self.images:
            del self.images[self.idx]
        self.total = len(self.images)
        print(f"Снимок {stem} исключён (перемещён в {self.excluded_dir})", flush=True)
        if self.total == 0:
            self.cur_stem = None
            self.cur_img = None
            self.cur_mask = None
            return
        if self.idx >= self.total:
            self.idx = self.total - 1
        self.load_pair(self.idx)
        self.redraw(force=True)

    def go_next(self):
        if self.idx >= self.total - 1:
            print("Это последний снимок.", flush=True)
            return
        self.leave_current()
        self.load_pair(self.idx + 1)
        self.redraw(force=True)

    def go_prev(self):
        if self.idx <= 0:
            print("Это первый снимок.", flush=True)
            return
        self.leave_current()
        self.load_pair(self.idx - 1)
        self.redraw(force=True)

    def run(self):
        KEY_LEFT, KEY_RIGHT = 2424832, 2555904
        KEY_DELETES = (65535, 3014656)
        print("Управление: ЛКМ рисовать, ПКМ стирать, S сохранить, D/→ следующий, A/← предыдущий, "
              "C очистить, R авто-маска, O overlay, +/- кисть, X/Delete исключить снимок, Q/Esc выход",
              flush=True)
        while True:
            key = cv2.waitKeyEx(0)
            if key in (ord("q"), ord("Q"), 27):
                self.leave_current()
                break
            elif key in (ord("x"), ord("X")) + KEY_DELETES:
                self.exclude_current()
                if not self.images:
                    print("Снимков больше не осталось.", flush=True)
                    break
            elif key in (ord("s"), ord("S")):
                self.save_mask()
                self.redraw(force=True)
            elif key in (ord("d"), ord("D"), ord("l"), ord("L"), KEY_RIGHT):
                self.go_next()
            elif key in (ord("a"), ord("A"), ord("j"), ord("J"), KEY_LEFT):
                self.go_prev()
            elif key in (ord("+"), ord("="), ord("]")):
                self.brush = int(np.clip(self.brush + 2, MIN_BRUSH, MAX_BRUSH))
                self.redraw(force=True)
            elif key in (ord("-"), ord("_"), ord("[")):
                self.brush = int(np.clip(self.brush - 2, MIN_BRUSH, MAX_BRUSH))
                self.redraw(force=True)
            elif key in (ord("c"), ord("C")):
                self.cur_mask[:] = 0
                self._sync_mask_small()
                self.dirty = True
                self.cur_source = "manual"
                self.redraw(force=True)
            elif key in (ord("r"), ord("R")):
                if self.cur_auto is not None:
                    self.cur_mask[:] = self.cur_auto
                else:
                    self.cur_mask[:] = 0
                self._sync_mask_small()
                self.dirty = True
                self.cur_source = "auto"
                self.redraw(force=True)
            elif key in (ord("o"), ord("O")):
                self.show_overlay = not self.show_overlay
                self.redraw(force=True)
            else:
                self.redraw(force=True)
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Ручная доработка масок (обезличенные снимки)")
    ap.add_argument("--images", required=True, help="папка с обезличенными снимками")
    ap.add_argument("--auto", default="", help="папка с автоматическими масками (может быть пустой)")
    ap.add_argument("--out", required=True, help="папка для итоговых масок")
    ap.add_argument("--start", default="", help="с какого sample_id начать (например, S0001)")
    ap.add_argument("--max-width", type=int, default=1500, help="ширина окна редактора в пикселях")
    ap.add_argument("--excluded", default="", help="папка для исключённых снимков (по умолчанию _excluded рядом с --out)")
    args = ap.parse_args()
    editor = MaskEditor(args.images, args.auto or None, args.out, start=args.start or None,
                        max_width=args.max_width, excluded_dir=args.excluded or None)
    editor.run()


if __name__ == "__main__":
    main()

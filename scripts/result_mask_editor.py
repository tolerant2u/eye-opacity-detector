# -*- coding: utf-8 -*-
"""Модальное окно уточнения маски помутнения после результата анализа.

Позволяет врачу поправить маску поверх снимка (кисть / ластик), с отменой,
повтором, масштабом и панорамированием. Исходная маска ИИ не изменяется:
окно возвращает новую итоговую маску, а приложение отдельно хранит AI-результат.
"""
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

FONT = "Segoe UI"
COLOR_BG = "#F2F5F9"
COLOR_WHITE = "#FFFFFF"
COLOR_BORDER = "#D9E2EC"
COLOR_TEXT = "#1F2937"
COLOR_MUTED = "#64748B"
COLOR_ACCENT = "#1565C0"
COLOR_ACCENT_DARK = "#0D47A1"
COLOR_SOFT = "#EAF2FB"
COLOR_WARN = "#8A5514"


class ResultMaskEditor(tk.Toplevel):
    PREVIEW_MAX_SIDE = 1600

    def __init__(self, parent, bgr, roi_mask, ai_mask, final_mask, ai_percent, title="Уточнение маски"):
        super().__init__(parent)
        self.parent = parent
        self.title(title)
        self.configure(bg=COLOR_BG)
        self.minsize(960, 640)
        self.transient(parent)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.result_mask = None

        self.bgr = bgr.copy()
        self.h, self.w = self.bgr.shape[:2]
        self.roi_mask = (roi_mask > 127).astype(np.uint8) * 255
        self.ai_mask = (ai_mask > 127).astype(np.uint8) * 255
        self.mask = (final_mask > 127).astype(np.uint8) * 255
        # База для отмены действий — маска на момент открытия окна
        # (если результат уже правился ранее, отмена не должна стирать прошлые правки).
        self.base_mask = self.mask.copy()
        self.ai_percent = float(ai_percent)
        self.roi_area = max(int(np.count_nonzero(self.roi_mask)), 1)

        # Кэш уменьшенных копий для быстрой перерисовки (как в mask_editor.py)
        sc = min(1.0, self.PREVIEW_MAX_SIDE / float(max(self.w, self.h)))
        self.prev_scale = sc
        self.pw = max(1, int(round(self.w * sc)))
        self.ph = max(1, int(round(self.h * sc)))
        rgb = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB)
        self.base_prev = cv2.resize(rgb, (self.pw, self.ph), interpolation=cv2.INTER_AREA) if sc < 1.0 else rgb.copy()
        self.roi_prev = cv2.resize(self.roi_mask, (self.pw, self.ph), interpolation=cv2.INTER_NEAREST)
        self.mask_prev = cv2.resize(self.mask, (self.pw, self.ph), interpolation=cv2.INTER_NEAREST)

        self.strokes = []
        self.redo_stack = []
        self.mode = "draw"
        self.view_mode = "overlay"
        self.brush = tk.IntVar(value=18)
        self.zoom_mult = 1.0
        self.fit_scale = 1.0
        self.view_scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._dragging = False
        self._panning = False
        self._cur_stroke = None
        self._last_full = None
        self._pan_start = None
        self._photo = None
        self._img_item = None
        self._redraw_after = None
        self._resize_after = None

        self._build_ui()
        self.bind("<Escape>", lambda _e: self._on_cancel())
        self.bind("<Control-z>", lambda _e: self.undo())
        self.bind("<Control-y>", lambda _e: self.redo())
        self.bind("<b>", lambda _e: self._set_mode("draw"))
        self.bind("<e>", lambda _e: self._set_mode("erase"))

        self.update_idletasks()
        W, H = 1200, 740
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = max(0, (sw - W) // 2)
        y = max(0, (sh - H) // 2 - 10)
        self.geometry(f"{W}x{H}+{x}+{y}")
        self.after(120, self._init_view)
        self._update_summary()

    # ---------- UI ----------
    def _tool_button(self, parent, text, command, primary=False, width=None):
        kw = dict(
            text=text, command=command, font=(FONT, 9),
            relief="flat", bd=0, highlightthickness=1,
            highlightbackground=COLOR_BORDER if not primary else COLOR_ACCENT,
            padx=10, pady=5, cursor="hand2", takefocus=1,
        )
        if width:
            kw["width"] = width
        btn = tk.Button(parent, **kw)
        self._style_tool_button(btn, primary=primary, active=False)
        return btn

    @staticmethod
    def _style_tool_button(btn, primary=False, active=False):
        if primary:
            btn.configure(bg=COLOR_ACCENT, fg=COLOR_WHITE, activebackground=COLOR_ACCENT_DARK,
                          activeforeground=COLOR_WHITE)
        elif active:
            btn.configure(bg=COLOR_ACCENT, fg=COLOR_WHITE, activebackground=COLOR_ACCENT_DARK,
                          activeforeground=COLOR_WHITE)
        else:
            btn.configure(bg="#F5F8FC", fg="#1F3A5F", activebackground="#E4EFFA",
                          activeforeground="#1F3A5F")

    def _build_ui(self):
        # Заголовок
        top = tk.Frame(self, bg=COLOR_WHITE)
        top.pack(fill="x")
        inner = tk.Frame(top, bg=COLOR_WHITE)
        inner.pack(fill="x", padx=16, pady=(10, 8))
        tk.Label(inner, text="Уточнение маски помутнения", font=(FONT, 14, "bold"),
                 bg=COLOR_WHITE, fg=COLOR_TEXT).pack(anchor="w")
        tk.Label(inner, text="Поправьте красную область: ЛКМ — рисовать, ПКМ — стирать. "
                             "После «Применить» процент и вердикт пересчитаются.",
                 font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(anchor="w", pady=(2, 0))
        tk.Frame(self, bg=COLOR_BORDER, height=1).pack(fill="x")

        # Панель инструментов
        tb = tk.Frame(self, bg=COLOR_WHITE, highlightbackground=COLOR_BORDER, highlightthickness=1, bd=0)
        tb.pack(fill="x", padx=12, pady=(8, 6))
        row1 = tk.Frame(tb, bg=COLOR_WHITE)
        row1.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(row1, text="Инструмент:", font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(side="left")
        self.btn_draw = self._tool_button(row1, "Кисть (B)", lambda: self._set_mode("draw"))
        self.btn_draw.pack(side="left", padx=(6, 4))
        self.btn_erase = self._tool_button(row1, "Ластик (E)", lambda: self._set_mode("erase"))
        self.btn_erase.pack(side="left", padx=(0, 14))

        tk.Label(row1, text="Кисть:", font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(side="left")
        self.scale_brush = ttk.Scale(row1, from_=2, to=60, orient="horizontal", length=150,
                                     variable=self.brush, command=self._on_brush_change)
        self.scale_brush.pack(side="left", padx=(6, 4))
        self.brush_label = tk.Label(row1, text="18 px", font=(FONT, 9), width=5, anchor="w",
                                    bg=COLOR_WHITE, fg=COLOR_TEXT)
        self.brush_label.pack(side="left", padx=(0, 14))

        tk.Label(row1, text="Показать:", font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(side="left")
        self.btn_view_overlay = self._tool_button(row1, "Наложение", lambda: self._set_view("overlay"))
        self.btn_view_overlay.pack(side="left", padx=(6, 4))
        self.btn_view_mask = self._tool_button(row1, "Маска", lambda: self._set_view("mask"))
        self.btn_view_mask.pack(side="left", padx=(0, 4))
        self.btn_view_image = self._tool_button(row1, "Снимок", lambda: self._set_view("image"))
        self.btn_view_image.pack(side="left")

        row2 = tk.Frame(tb, bg=COLOR_WHITE)
        row2.pack(fill="x", padx=10, pady=(2, 8))
        self.btn_undo = self._tool_button(row2, "Отменить", self.undo)
        self.btn_undo.pack(side="left", padx=(0, 4))
        self.btn_redo = self._tool_button(row2, "Повторить", self.redo)
        self.btn_redo.pack(side="left", padx=(0, 4))
        self.btn_reset = self._tool_button(row2, "Сбросить к ИИ", self._reset_to_ai)
        self.btn_reset.pack(side="left", padx=(0, 14))

        tk.Label(row2, text="Масштаб:", font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(side="left")
        self.btn_zoom_out = self._tool_button(row2, "−", lambda: self._zoom_step(1 / 1.25), width=2)
        self.btn_zoom_out.pack(side="left", padx=(6, 2))
        self.zoom_label = tk.Label(row2, text="100%", font=(FONT, 9), width=6, anchor="center",
                                   bg=COLOR_WHITE, fg=COLOR_TEXT)
        self.zoom_label.pack(side="left")
        self.btn_zoom_in = self._tool_button(row2, "+", lambda: self._zoom_step(1.25), width=2)
        self.btn_zoom_in.pack(side="left", padx=(2, 4))
        self.btn_zoom_fit = self._tool_button(row2, "По размеру", self._zoom_fit)
        self.btn_zoom_fit.pack(side="left", padx=(0, 14))

        self.summary_label = tk.Label(row2, text="", font=(FONT, 9, "bold"), bg=COLOR_WHITE, fg=COLOR_MUTED)
        self.summary_label.pack(side="right")

        # Canvas
        self.canvas = tk.Canvas(self, bg="#111827", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        self.canvas.bind("<ButtonPress-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<ButtonPress-3>", self._on_right_down)
        self.canvas.bind("<B3-Motion>", self._on_right_move)
        self.canvas.bind("<ButtonRelease-3>", self._on_right_up)
        self.canvas.bind("<ButtonPress-2>", self._on_pan_down)
        self.canvas.bind("<B2-Motion>", self._on_pan_move)
        self.canvas.bind("<ButtonRelease-2>", self._on_pan_up)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # Нижняя строка
        bottom = tk.Frame(self, bg=COLOR_BG)
        bottom.pack(fill="x", padx=12, pady=(0, 10))
        tk.Label(bottom, text="ЛКМ — рисовать · ПКМ — стирать · колесо — масштаб · СКМ — перемещение",
                 font=(FONT, 9), bg=COLOR_BG, fg=COLOR_MUTED).pack(side="left")
        btn_apply = self._tool_button(bottom, "Применить", self._on_apply, primary=True)
        btn_apply.pack(side="right", padx=(8, 0))
        btn_cancel = self._tool_button(bottom, "Отмена", self._on_cancel)
        btn_cancel.pack(side="right")
        self._refresh_tool_buttons()

    def _refresh_tool_buttons(self):
        self._style_tool_button(self.btn_draw, active=(self.mode == "draw"))
        self._style_tool_button(self.btn_erase, active=(self.mode == "erase"))
        self._style_tool_button(self.btn_view_overlay, active=(self.view_mode == "overlay"))
        self._style_tool_button(self.btn_view_mask, active=(self.view_mode == "mask"))
        self._style_tool_button(self.btn_view_image, active=(self.view_mode == "image"))
        for b, ok in ((self.btn_undo, bool(self.strokes)), (self.btn_redo, bool(self.redo_stack)),
                      (self.btn_reset, not np.array_equal(self.mask, self.ai_mask))):
            b.configure(state="normal" if ok else "disabled",
                        bg="#F5F8FC" if ok else "#F1F5F9",
                        fg="#1F3A5F" if ok else "#94A3B8",
                        cursor="hand2" if ok else "arrow")

    def _set_mode(self, mode):
        self.mode = mode
        self._refresh_tool_buttons()

    def _set_view(self, view):
        self.view_mode = view
        self._refresh_tool_buttons()
        self._redraw()

    def _on_brush_change(self, _value=None):
        self.brush_label.config(text=f"{int(round(float(self.brush.get())))} px")

    # ---------- отображение / масштаб ----------
    def _init_view(self):
        if not self.winfo_exists():
            return
        self._fit_view()
        self._redraw()

    def _fit_view(self, keep_center=True):
        cw = max(self.canvas.winfo_width(), 100)
        ch = max(self.canvas.winfo_height(), 100)
        self.fit_scale = min(cw / float(self.w), ch / float(self.h))
        self.view_scale = self.fit_scale * self.zoom_mult
        dw, dh = self.w * self.view_scale, self.h * self.view_scale
        self.pan_x = (cw - dw) / 2.0
        self.pan_y = (ch - dh) / 2.0
        self.zoom_label.config(text=f"{int(round(self.zoom_mult * 100))}%")

    def _clamp_pan(self):
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        dw, dh = self.w * self.view_scale, self.h * self.view_scale
        if dw <= cw:
            self.pan_x = (cw - dw) / 2.0
        else:
            self.pan_x = min(0.0, max(cw - dw, self.pan_x))
        if dh <= ch:
            self.pan_y = (ch - dh) / 2.0
        else:
            self.pan_y = min(0.0, max(ch - dh, self.pan_y))

    def _zoom_at(self, factor, cx, cy):
        old = self.view_scale
        img_x = (cx - self.pan_x) / max(old, 1e-9)
        img_y = (cy - self.pan_y) / max(old, 1e-9)
        self.zoom_mult = float(np.clip(self.zoom_mult * factor, 1.0, 4.0))
        self.view_scale = self.fit_scale * self.zoom_mult
        if self.zoom_mult <= 1.0001:
            cw = max(self.canvas.winfo_width(), 1)
            ch = max(self.canvas.winfo_height(), 1)
            self.pan_x = (cw - self.w * self.view_scale) / 2.0
            self.pan_y = (ch - self.h * self.view_scale) / 2.0
        else:
            self.pan_x = cx - img_x * self.view_scale
            self.pan_y = cy - img_y * self.view_scale
            self._clamp_pan()
        self.zoom_label.config(text=f"{int(round(self.zoom_mult * 100))}%")
        self._redraw()

    def _zoom_step(self, factor):
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        self._zoom_at(factor, cw / 2.0, ch / 2.0)

    def _zoom_fit(self):
        self.zoom_mult = 1.0
        self._fit_view()
        self._redraw()

    def _on_wheel(self, event):
        factor = 1.12 if event.delta > 0 else 1 / 1.12
        self._zoom_at(factor, event.x, event.y)

    def _on_canvas_configure(self, _event=None):
        if self._resize_after is not None:
            try:
                self.after_cancel(self._resize_after)
            except Exception:
                pass
        self._resize_after = self.after(80, self._apply_resize)

    def _apply_resize(self):
        self._resize_after = None
        if not self.winfo_exists():
            return
        cw = max(self.canvas.winfo_width(), 100)
        ch = max(self.canvas.winfo_height(), 100)
        old_fit = self.fit_scale
        self.fit_scale = min(cw / float(self.w), ch / float(self.h))
        self.view_scale = self.fit_scale * self.zoom_mult
        if self.zoom_mult <= 1.0001:
            self._fit_view()
        else:
            # сохраняем центр видимой области
            if old_fit > 0:
                k = self.view_scale / (old_fit * self.zoom_mult) if self.zoom_mult else 1.0
            self._clamp_pan()
        self._redraw()

    def _redraw(self):
        if not self.winfo_exists():
            return
        self._redraw_after = None
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        base = self.base_prev
        if self.view_mode == "overlay":
            comp = base.copy()
            mm = self.mask_prev > 127
            if mm.any():
                comp[mm] = (0.45 * comp[mm].astype(np.float32) +
                            0.55 * np.array([255, 0, 0], dtype=np.float32)).astype(np.uint8)
        elif self.view_mode == "mask":
            comp = cv2.cvtColor(self.mask_prev, cv2.COLOR_GRAY2RGB)
        else:
            comp = base.copy()

        r = self.view_scale / max(self.prev_scale, 1e-9)  # canvas px на 1 px preview
        px0 = max(0.0, (0.0 - self.pan_x) / r)
        py0 = max(0.0, (0.0 - self.pan_y) / r)
        px1 = min(float(self.pw), (cw - self.pan_x) / r)
        py1 = min(float(self.ph), (ch - self.pan_y) / r)
        canvas_rgb = np.full((ch, cw, 3), (17, 24, 39), dtype=np.uint8)
        if px1 > px0 and py1 > py0:
            x0 = max(0, int(np.floor(px0)))
            y0 = max(0, int(np.floor(py0)))
            x1 = min(self.pw, int(np.ceil(px1)))
            y1 = min(self.ph, int(np.ceil(py1)))
            if x1 > x0 and y1 > y0:
                crop = comp[y0:y1, x0:x1]
                dw = max(1, int(round((x1 - x0) * r)))
                dh = max(1, int(round((y1 - y0) * r)))
                interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
                resized = cv2.resize(crop, (dw, dh), interpolation=interp)
                tx = int(round(self.pan_x + x0 * r))
                ty = int(round(self.pan_y + y0 * r))
                sx0, sy0 = max(0, -tx), max(0, -ty)
                dx0, dy0 = max(0, tx), max(0, ty)
                wcopy = min(dw - sx0, cw - dx0)
                hcopy = min(dh - sy0, ch - dy0)
                if wcopy > 0 and hcopy > 0:
                    canvas_rgb[dy0:dy0 + hcopy, dx0:dx0 + wcopy] = resized[sy0:sy0 + hcopy, sx0:sx0 + wcopy]
        self._photo = ImageTk.PhotoImage(Image.fromarray(canvas_rgb))
        if self._img_item is None:
            self._img_item = self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        else:
            self.canvas.itemconfig(self._img_item, image=self._photo)

    def _request_redraw(self):
        if self._redraw_after is None:
            self._redraw_after = self.after(15, self._redraw)

    # ---------- рисование ----------
    def _canvas_to_full(self, cx, cy):
        fx = (cx - self.pan_x) / max(self.view_scale, 1e-9)
        fy = (cy - self.pan_y) / max(self.view_scale, 1e-9)
        return fx, fy

    def _full_to_prev(self, fx, fy):
        return int(round(fx * self.prev_scale)), int(round(fy * self.prev_scale))

    def _brush_radius_full(self):
        return max(1, int(round(float(self.brush.get()) / max(self.view_scale, 1e-9))))

    def _clip_masks(self):
        self.mask[self.roi_mask == 0] = 0
        self.mask_prev[self.roi_prev == 0] = 0

    def _draw_segment(self, p1, p2, r_full, value):
        r_full = max(1, int(r_full))
        thick = max(1, r_full * 2)
        if p1 == p2:
            cv2.circle(self.mask, p2, r_full, value, -1)
        else:
            cv2.line(self.mask, p1, p2, value, thickness=thick)
            cv2.circle(self.mask, p2, r_full, value, -1)
        q1 = self._full_to_prev(*p1)
        q2 = self._full_to_prev(*p2)
        r_prev = max(1, int(round(r_full * self.prev_scale)))
        if q1 == q2:
            cv2.circle(self.mask_prev, q2, r_prev, value, -1)
        else:
            cv2.line(self.mask_prev, q1, q2, value, thickness=max(1, r_prev * 2))
            cv2.circle(self.mask_prev, q2, r_prev, value, -1)
        self._clip_masks()

    def _start_stroke(self, cx, cy, mode):
        fx, fy = self._canvas_to_full(cx, cy)
        if not (0 <= fx < self.w and 0 <= fy < self.h):
            return
        p = (int(round(fx)), int(round(fy)))
        p = (max(0, min(self.w - 1, p[0])), max(0, min(self.h - 1, p[1])))
        r_full = self._brush_radius_full()
        self._cur_stroke = {"mode": mode, "points": [p], "radius": r_full}
        self._last_full = p
        self._dragging = True
        self._draw_segment(p, p, r_full, 255 if mode == "draw" else 0)
        self._redraw()

    def _move_stroke(self, cx, cy):
        if not self._dragging or self._cur_stroke is None:
            return
        fx, fy = self._canvas_to_full(cx, cy)
        fx = max(0.0, min(self.w - 1.001, fx))
        fy = max(0.0, min(self.h - 1.001, fy))
        p = (int(round(fx)), int(round(fy)))
        if p == self._last_full:
            return
        r_full = self._cur_stroke["radius"]
        val = 255 if self._cur_stroke["mode"] == "draw" else 0
        self._draw_segment(self._last_full, p, r_full, val)
        self._cur_stroke["points"].append(p)
        self._last_full = p
        self._request_redraw()

    def _end_stroke(self):
        if not self._dragging or self._cur_stroke is None:
            self._dragging = False
            self._cur_stroke = None
            return
        self.strokes.append(self._cur_stroke)
        self.redo_stack.clear()
        self._cur_stroke = None
        self._dragging = False
        self._last_full = None
        self._update_summary()
        self._refresh_tool_buttons()
        self._redraw()

    def _on_left_down(self, event):
        self._start_stroke(event.x, event.y, "draw")

    def _on_left_move(self, event):
        self._move_stroke(event.x, event.y)

    def _on_left_up(self, event):
        self._end_stroke()

    def _on_right_down(self, event):
        self._start_stroke(event.x, event.y, "erase")

    def _on_right_move(self, event):
        self._move_stroke(event.x, event.y)

    def _on_right_up(self, event):
        self._end_stroke()

    # ---------- панорамирование ----------
    def _on_pan_down(self, event):
        if self.zoom_mult <= 1.0001:
            return
        self._panning = True
        self._pan_start = (event.x, event.y, self.pan_x, self.pan_y)

    def _on_pan_move(self, event):
        if not self._panning or self._pan_start is None:
            return
        sx, sy, px, py = self._pan_start
        self.pan_x = px + (event.x - sx)
        self.pan_y = py + (event.y - sy)
        self._clamp_pan()
        self._request_redraw()

    def _on_pan_up(self, _event):
        self._panning = False
        self._pan_start = None

    # ---------- история / сброс ----------
    def _replay_strokes(self):
        self.mask = self.base_mask.copy()
        for st in self.strokes:
            val = 255 if st["mode"] == "draw" else 0
            r = max(1, int(st["radius"]))
            pts = st["points"]
            for i, p in enumerate(pts):
                if i == 0:
                    cv2.circle(self.mask, p, r, val, -1)
                else:
                    cv2.line(self.mask, pts[i - 1], p, val, thickness=max(1, r * 2))
                    cv2.circle(self.mask, p, r, val, -1)
        self.mask[self.roi_mask == 0] = 0
        self.mask_prev = cv2.resize(self.mask, (self.pw, self.ph), interpolation=cv2.INTER_NEAREST)
        self.mask_prev[self.roi_prev == 0] = 0

    def undo(self):
        if not self.strokes:
            return
        self.redo_stack.append(self.strokes.pop())
        self._replay_strokes()
        self._update_summary()
        self._refresh_tool_buttons()
        self._redraw()

    def redo(self):
        if not self.redo_stack:
            return
        self.strokes.append(self.redo_stack.pop())
        self._replay_strokes()
        self._update_summary()
        self._refresh_tool_buttons()
        self._redraw()

    def _reset_to_ai(self):
        if np.array_equal(self.mask, self.ai_mask):
            return
        if not messagebox.askyesno("Сбросить к ИИ",
                                   "Вернуть маску к исходному результату ИИ?\nВсе ручные правки будут удалены.",
                                   parent=self):
            return
        self.base_mask = self.ai_mask.copy()
        self.strokes.clear()
        self.redo_stack.clear()
        self._replay_strokes()
        self._update_summary()
        self._refresh_tool_buttons()
        self._redraw()

    def _current_percent(self):
        area = int(np.count_nonzero((self.mask > 127) & (self.roi_mask > 127)))
        return 100.0 * area / self.roi_area

    def _update_summary(self):
        cur = self._current_percent()
        changed = not np.array_equal(self.mask, self.ai_mask)
        txt = f"ИИ: {self.ai_percent:.2f}%  →  сейчас: {cur:.2f}%  ({'изменено' if changed else 'без изменений'})"
        self.summary_label.config(text=txt, fg=COLOR_WARN if changed else COLOR_MUTED)

    # ---------- завершение ----------
    def _on_apply(self):
        self.result_mask = cv2.bitwise_and(self.mask, self.roi_mask)
        self.destroy()

    def _on_cancel(self):
        changed = not np.array_equal(self.mask, self.ai_mask)
        if changed:
            if not messagebox.askyesno("Закрыть редактор",
                                       "Закрыть окно без применения правок маски?",
                                       parent=self):
                return
        self.result_mask = None
        self.destroy()

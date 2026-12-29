import os
import sys
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import cv2
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from eye_gate import EyeGate
from result_mask_editor import ResultMaskEditor


#Поиск файлов и базовые настройки нейросети
def resource_path(name: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


def find_resource_path(name: str) -> str:
    """Найти вспомогательный файл (модель фильтра, ONNX, meta) в исходниках или в exe."""
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", name),
        resource_path(name),
        os.path.join(os.path.dirname(os.path.abspath(sys.executable)), name),
        os.path.join(os.getcwd(), name),
    ]
    for p in candidates:
        p = os.path.abspath(p)
        if os.path.exists(p):
            return p
    return ""
# Файл, где хранится путь к модели, выбранный пользователем.
# В frozen-сборке (в т.ч. onefile) храним рядом с exe, а не во временной папке _MEIxxxx.
if getattr(sys, "frozen", False):
    MODEL_PATH_FILE = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "model_path.txt")
else:
    MODEL_PATH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_path.txt")


def _read_saved_model_path() -> str:
    """Прочитать сохранённый путь к модели, если он есть."""
    try:
        if os.path.exists(MODEL_PATH_FILE):
            with open(MODEL_PATH_FILE, "r", encoding="utf-8") as f:
                p = f.read().strip()
            if p and os.path.exists(p):
                return p
    except Exception:
        pass
    return ""


def _save_model_path(path: str) -> None:
    """Сохранить путь к модели в файл."""
    try:
        with open(MODEL_PATH_FILE, "w", encoding="utf-8") as f:
            f.write(path)
    except Exception:
        pass


# Ищем модель в нескольких местах, чтобы программа не падала из-за пути
def find_model_path() -> str:
    # 1. Сохранённый пользователем путь
    saved = _read_saved_model_path()
    if saved:
        return saved

    # 2. Стандартные места
    candidates = [
        # В папке models рядом со скриптом (при запуске из исходников — приоритет)
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "unet_corneal_opacity.pt"),
        # В exe-сборке: _internal\unet_corneal_opacity.pt (упакована в .spec)
        resource_path("unet_corneal_opacity.pt"),
        # Рядом с exe (можно обновить модель без пересборки)
        os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "unet_corneal_opacity.pt"),
        # В текущей директории
        os.path.join(os.getcwd(), "unet_corneal_opacity.pt"),
        # Рядом со скриптом (старая копия)
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "unet_corneal_opacity.pt"),
    ]
    seen = set()
    for path in candidates:
        path = os.path.abspath(path)
        if path in seen:
            continue
        seen.add(path)
        if os.path.exists(path):
            return path
    return os.path.abspath(candidates[0])
# Параметры работы сети (взяты вместе с архитектрурой Unet с открытых источников)
MODEL_PATH = find_model_path()
UNET_INPUT_SIZE = 256  # Сеть обучена на картинках 256x256

# Порог подбирается по уверенности сети: когда она уверена, режем строже, когда сомневается — даём более чувствительный режим.
P95_SWITCH = 0.65  # Граница "уверенности": выше - уверена, ниже - не уверена
THR_STRICT = 0.65  # Строгий порог
THR_SENSITIVE = 0.50  # Чувствительный порог (для ResNet18 U-Net: 0.50 вместо 0.45)
THR_CLAMP_MIN = 0.25  # Нижняя граница порога
THR_CLAMP_MAX = 0.90  # Верхняя граница порога
OVERLAY_ALPHA = 0.45  # Прозрачность красной маски

# Мелкие области чаще всего оказываются шумом, поэтому их отсекаем.
MIN_AREA_STRICT = 200  # Когда сеть уверена - удаляем всё мельче 200 пикселей
MIN_AREA_SENSITIVE = 60  # Когда сомневается - оставляем даже мелкое

# Если итог совсем маленький, считаем это шумом, а не реальным помутнением.
NOISE_FLOOR_PERCENT = 1.0
# Морфология помогает пригладить маску и убрать случайные артефакты.
OPEN_KERNEL = (3, 3)
CLOSE_KERNEL = (3, 3)
DILATE_KERNEL = (3, 3)
DILATE_ITERS = 2  # Сколько раз расширять

# Этот блок можно включить, если сеть начинает путать центр глаза с помутнением.
# Сейчас он выключен.
CENTER_CUT_ENABLE = False
CENTER_CUT_RADIUS_STRICT = 0.25  # Радиус выреза как доля от меньшей стороны картинки

# Пороги для вердикта (в процентах помутнения)
VERDICT_NORMAL_MAX = 5.0      # до 5% — норма
VERDICT_MODERATE_MAX = 20.0   # 5–20% — умеренное
# выше 20% — выраженное

# Дисклеймер
DISCLAIMER_TEXT = (
    "Результаты носят информационный характер и не заменяют "
    "консультацию врача-офтальмолога."
)


def verdict_from_percent(percent: float):
    """Вернуть (текст, цвет) вердикта по проценту помутнения."""
    if percent < VERDICT_NORMAL_MAX:
        return "Норма", "#2e7d32"  # зелёный
    if percent < VERDICT_MODERATE_MAX:
        return "Умеренное помутнение", "#f9a825"  # жёлтый
    return "Выраженное помутнение", "#c62828"  # красный


# Всплывающие подсказки в интерфейсе
class ToolTip:
    def __init__(self, widget, text: str, wraplength: int = 360):
        self.widget = widget
        self.text = text
        self.wraplength = wraplength
        self.tipwin = None
        # Подсказка открывается по наведению и по клику.
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)
        widget.bind("<Button-1>", self.show)
        widget.bind("<Destroy>", self.hide)
    def show(self, event=None):
        if self.tipwin is not None:
            return
        #Небольшое отдельное окно рядом с элементом
        x = self.widget.winfo_rootx() + self.widget.winfo_width() + 8
        y = self.widget.winfo_rooty()
        self.tipwin = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            tw, text=self.text, justify="left", background="#ffffe0",
            relief="solid", borderwidth=1, font=("Arial", 10),
            wraplength=self.wraplength
        )
        label.pack(ipadx=8, ipady=6)
    def hide(self, event=None):
        if self.tipwin is not None:
            self.tipwin.destroy()
            self.tipwin = None

#Базовые функции для работы с изображениями
#Эти функции используются и в одиночном анализе, и в сравнении двух снимков.
def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Перевести PIL-изображение в формат OpenCV (BGR)."""
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
#Перевести изображение из OpenCV обратно в PIL
def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)
#Накладываем маску
def overlay_mask_bgr(bgr: np.ndarray, mask255: np.ndarray, alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    overlay = bgr.copy()
    overlay[mask255 == 255] = (0, 0, 255)
    return cv2.addWeighted(overlay, alpha, bgr, 1 - alpha, 0)
def roi_circle_to_mask(h: int, w: int, circle):
    if circle is None:
        return np.full((h, w), 255, dtype=np.uint8)
    cx, cy, r = circle
    # На всякий случай ограничиваем координаты границами изображения
    cx = int(np.clip(cx, 0, w - 1))
    cy = int(np.clip(cy, 0, h - 1))
    r = int(max(5, r))  # Минимальный радиус 5
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(m, (cx, cy), r, 255, -1)
    return m
def draw_roi_circle(bgr: np.ndarray, circle):
    out = bgr.copy()
    if circle is None:
        return out
    cx, cy, r = circle
    cv2.circle(out, (int(cx), int(cy)), int(r), (0, 255, 255), 2)
    cv2.circle(out, (int(cx), int(cy)), 2, (0, 255, 255), -1)
    return out
def compute_percent_from_mask(mask255: np.ndarray, roi_mask255: np.ndarray):
    m = (mask255 > 127).astype(np.uint8) * 255
    # Оставляем только пиксели внутри ROI
    m = cv2.bitwise_and(m, roi_mask255)
    opacity_area = int(np.sum(m == 255))
    roi_area = int(np.sum(roi_mask255 == 255))
    percent = 100.0 * opacity_area / max(roi_area, 1)
    return percent, m
def keep_large_components(mask255: np.ndarray, min_area: int) -> np.ndarray:
    m = (mask255 > 127).astype(np.uint8)
    # Ищем связные компоненты и фильтруем их по площади
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask255, dtype=np.uint8)
    # Векторизованная фильтрация: оставляем только компоненты с площадью >= min_area
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = np.where(areas >= int(min_area))[0] + 1  # +1, т.к. 0 — фон
    if keep_ids.size == 0:
        return np.zeros_like(mask255, dtype=np.uint8)
    out = np.isin(labels, keep_ids).astype(np.uint8) * 255
    return out


# Архитектура U-Net с pretrained-энкодером ResNet18 (segmentation_models_pytorch)
# Нормализация ImageNet выполняется внутри forward, поэтому на вход подаются
# обычные RGB-изображения в диапазоне 0..1, как и раньше.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class UNet(smp.Unet):
    """U-Net с энкодером ResNet18; веса энкодера загружаются из чекпоинта."""

    def __init__(self):
        super().__init__(
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=3,
            classes=1,
        )

    def forward(self, x):
        mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return super().forward((x - mean) / std)


def pick_device():
    """Выбрать устройство: CUDA, DirectML или CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml
        return torch_directml.device()
    except Exception:
        return torch.device("cpu")
def load_unet_model(model_path: str):
    """Загрузить веса модели и подготовить её к инференсу."""
    if not os.path.exists(model_path):
        return None, None, f"Файл модели не найден: {model_path}"
    device = pick_device()
    try:
        # Загружаем веса на CPU — это работает для любого устройства (CUDA, DirectML, CPU).
        # DirectML-устройство нельзя передать в map_location напрямую.
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model = UNet()
        model.load_state_dict(state)
        model = model.to(device)
        model.eval()  # режим инференса
        return model, device, f"U-Net загружен. Устройство: {device}"
    except Exception as e:
        return None, None, f"Ошибка загрузки U-Net: {e}"
@torch.no_grad()  # здесь градиенты не нужны, мы только предсказываем
def unet_predict_mask_255(model: nn.Module, device: torch.device, bgr: np.ndarray, roi_mask255: np.ndarray):
    """Прогнать одно изображение через U-Net и вернуть итоговую маску."""
    model.eval()  # защита от случайного train-режима
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Сеть обучалась на 256x256, поэтому приводим вход к этому размеру
    small = cv2.resize(rgb, (UNET_INPUT_SIZE, UNET_INPUT_SIZE), interpolation=cv2.INTER_AREA)
    x = (small.astype(np.float32) / 255.0)
    x_t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)

    # TTA: усредняем предсказания по 4 флипам
    probs_list = []
    for flip_h in (False, True):
        for flip_v in (False, True):
            x_aug = x_t
            if flip_h:
                x_aug = torch.flip(x_aug, dims=[3])
            if flip_v:
                x_aug = torch.flip(x_aug, dims=[2])
            logits = model(x_aug)
            p = torch.sigmoid(logits)
            if flip_h:
                p = torch.flip(p, dims=[3])
            if flip_v:
                p = torch.flip(p, dims=[2])
            probs_list.append(p)
    probs = torch.stack(probs_list, dim=0).mean(dim=0)[0, 0].detach().cpu().numpy()

    # Оцениваем, насколько уверенно сеть вообще видит область
    p95 = float(np.percentile(probs, 95))

    # Порог делаем адаптивным
    thr = THR_SENSITIVE if p95 < P95_SWITCH else THR_STRICT
    thr = float(np.clip(thr, THR_CLAMP_MIN, THR_CLAMP_MAX))

    # Бинаризуем результат и возвращаемся к исходному размеру
    mask_small = (probs >= thr).astype(np.uint8) * 255
    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

    # За пределами ROI маска не нужна
    mask = cv2.bitwise_and(mask, roi_mask255)

    # Этот кусок можно включать для дополнительной защиты от ложных срабатываний
    if CENTER_CUT_ENABLE and p95 < P95_SWITCH:
        hh, ww = mask.shape
        cx, cy = ww // 2, hh // 2
        r_inner = int(CENTER_CUT_RADIUS_STRICT * min(hh, ww))
        inner = np.zeros_like(mask)
        cv2.circle(inner, (cx, cy), r_inner, 255, -1)
        mask[inner == 255] = 0
        mask = cv2.bitwise_and(mask, roi_mask255)

    # Финальная чистка маски
    min_area = MIN_AREA_SENSITIVE if p95 < P95_SWITCH else MIN_AREA_STRICT
    mask = keep_large_components(mask, min_area=min_area)

    # Чистим шум и слегка закрываем дырки
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, OPEN_KERNEL)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, CLOSE_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)

    # Чуть расширяем маску, чтобы не обрезать край области
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, DILATE_KERNEL)
    mask = cv2.dilate(mask, k_dil, iterations=DILATE_ITERS)

    # И ещё раз ограничиваем всё ROI
    mask = cv2.bitwise_and(mask, roi_mask255)

    return mask, thr, p95, min_area


# ===== Панель изображения и выбор ROI =====
# загрузка изображения, показ и ручной выбор области интереса.


# ===================== ЦВЕТА, ШРИФТЫ, КНОПКИ =====================
COLOR_BG = "#F2F5F9"
COLOR_WHITE = "#FFFFFF"
COLOR_BORDER = "#D9E2EC"
COLOR_TEXT = "#1F2937"
COLOR_MUTED = "#64748B"
COLOR_ACCENT = "#1565C0"
COLOR_ACCENT_DARK = "#0D47A1"
COLOR_ACCENT_SOFT = "#EAF2FB"
COLOR_GOOD = "#1B5E20"
COLOR_GOOD_BG = "#EAF6EC"
COLOR_GOOD_BORDER = "#A5D6A7"
COLOR_WARN = "#8A5514"
COLOR_WARN_BG = "#FFF4E0"
COLOR_WARN_BORDER = "#F0B35B"
COLOR_BAD = "#B71C1C"
COLOR_BAD_BG = "#FDECEC"
COLOR_BAD_BORDER = "#E57373"
FONT = "Segoe UI"


def verdict_palette(verdict_text: str):
    """Цвета карточки вердикта: (текст, фон, рамка)."""
    if verdict_text == "Норма":
        return COLOR_GOOD, COLOR_GOOD_BG, COLOR_GOOD_BORDER
    if verdict_text == "Умеренное помутнение":
        return COLOR_WARN, COLOR_WARN_BG, COLOR_WARN_BORDER
    return COLOR_BAD, COLOR_BAD_BG, COLOR_BAD_BORDER


class AppButton(tk.Button):
    """Плоская кнопка с понятными состояниями (обычная / наведение / выключена)."""

    _PALETTES = {
        "primary": {
            "bg": COLOR_ACCENT, "hover": COLOR_ACCENT_DARK, "fg": COLOR_WHITE,
            "disabled_bg": "#A9B8C8", "disabled_fg": "#F1F5F9", "border": "",
        },
        "secondary": {
            "bg": "#F5F8FC", "hover": "#E4EFFA", "fg": "#1F3A5F",
            "disabled_bg": "#F1F5F9", "disabled_fg": "#94A3B8", "border": "#B9C9DA",
        },
        "ghost": {
            "bg": None, "hover": COLOR_ACCENT_SOFT, "fg": COLOR_ACCENT,
            "disabled_bg": None, "disabled_fg": "#94A3B8", "border": "",
        },
        "soft": {
            "bg": "#F5F8FC", "hover": "#E4EFFA", "fg": "#1F3A5F",
            "disabled_bg": "#F1F5F9", "disabled_fg": "#94A3B8", "border": "#C9D6E3",
        },
    }

    def __init__(self, parent, text="", command=None, kind="secondary", **kw):
        self._kind = kind
        self._enabled = True
        pal = self._PALETTES[kind]
        parent_bg = parent.cget("bg")
        self._base_bg = pal["bg"] if pal["bg"] is not None else parent_bg
        self._hover_bg = pal["hover"]
        self._fg = pal["fg"]
        self._disabled_bg = pal["disabled_bg"] if pal["disabled_bg"] is not None else parent_bg
        self._disabled_fg = pal["disabled_fg"]

        font = kw.pop("font", (FONT, 10, "bold" if kind == "primary" else "normal"))
        padx = kw.pop("padx", 22 if kind == "primary" else 14 if kind in ("secondary", "soft") else 10)
        pady = kw.pop("pady", 9 if kind == "primary" else 7 if kind in ("secondary", "soft") else 5)

        options = dict(
            text=text, command=command, font=font,
            bg=self._base_bg, fg=self._fg,
            activebackground=self._hover_bg, activeforeground=self._fg,
            disabledforeground=self._disabled_fg,
            relief="flat", bd=0, highlightthickness=0,
            padx=padx, pady=pady, cursor="hand2", takefocus=1,
        )
        if pal["border"]:
            options.update(highlightthickness=1, highlightbackground=pal["border"],
                           highlightcolor=COLOR_ACCENT)
        options.update(kw)
        super().__init__(parent, **options)
        self.bind("<Enter>", self._on_enter, add="+")
        self.bind("<Leave>", self._on_leave, add="+")

    def _on_enter(self, _event=None):
        if self._enabled:
            self.configure(bg=self._hover_bg)

    def _on_leave(self, _event=None):
        if self._enabled:
            self.configure(bg=self._base_bg)

    def set_enabled(self, enabled: bool):
        self._enabled = bool(enabled)
        if self._enabled:
            self.configure(state="normal", bg=self._base_bg, fg=self._fg, cursor="hand2")
        else:
            self.configure(state="disabled", bg=self._disabled_bg, fg=self._disabled_fg, cursor="arrow")


# ===== Панель изображения и выбор ROI =====
class ImagePanel(tk.Frame):
    """Карточка снимка: заголовок, бейдж состояния, поле изображения и подсказка."""

    def __init__(self, parent, title: str, empty_action: str = "Нажмите кнопку загрузки выше", on_edit=None):
        super().__init__(parent, bg=COLOR_WHITE, highlightbackground=COLOR_BORDER,
                         highlightthickness=1, bd=0)
        self._empty_action = empty_action
        self._on_edit = on_edit
        self._result_shown = False
        self._result_has_mask = True
        self._has_result = False
        self._edited = False
        self._hint_override = None
        self._gate_result = None

        header = tk.Frame(self, bg=COLOR_WHITE)
        self.header = header
        header.pack(fill="x", padx=14, pady=(10, 0))
        self.title_label = tk.Label(header, text=title, font=(FONT, 11, "bold"),
                                    bg=COLOR_WHITE, fg=COLOR_TEXT)
        self.title_label.pack(side="left")
        self.badge_label = tk.Label(header, text="", font=(FONT, 9), padx=9, pady=2)
        self.badge_label.pack(side="right")
        self.edit_btn = AppButton(header, text="Уточнить маску", command=self._edit_clicked,
                                  kind="soft", font=(FONT, 8), padx=8, pady=3)

        # Небольшой запрошенный размер: canvas растягивается по факту, не выталкивая подсказку
        self.canvas = tk.Canvas(self, bg="#FBFCFE", highlightthickness=0, bd=0,
                                cursor="arrow", width=200, height=100)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=(8, 4))

        self.hint_label = tk.Label(self, text="", font=(FONT, 9),
                                   bg=COLOR_WHITE, fg=COLOR_MUTED, anchor="w")
        self.hint_label.pack(fill="x", padx=14, pady=(0, 9))

        # Баннер проверки снимка — отдельной строкой между заголовком и canvas,
        # чтобы не перекрывать изображение.
        self.banner = tk.Frame(self, bg=COLOR_BAD_BG, highlightthickness=1,
                               highlightbackground=COLOR_BAD_BORDER, bd=0)
        self.banner_title = tk.Label(self.banner, text="", font=(FONT, 10, "bold"),
                                     bg=COLOR_BAD_BG, fg=COLOR_BAD, wraplength=560, justify="center")
        self.banner_title.pack(padx=14, pady=(7, 2))
        self.banner_msg = tk.Label(self.banner, text="", font=(FONT, 9),
                                   bg=COLOR_BAD_BG, fg=COLOR_TEXT, wraplength=560, justify="center")
        self.banner_msg.pack(padx=14, pady=(0, 7))

        # Исходное изображение и то, что сейчас реально видно на экране
        self.pil_original = None
        self.bgr_original = None
        self.pil_shown = None
        self.tk_img = None
        # Параметры отображения на Canvas
        self.display_scale = 1.0
        self.display_offset = (0, 0)
        # ROI храним в координатах исходного изображения
        self.roi_circle_orig = None
        # Переменные для ручного рисования круга
        self._dragging = False
        self._center_orig = None
        self._oval_id = None
        # Дебаунс при ресайзе
        self._redraw_after_id = None

        # События мыши
        self.canvas.bind("<ButtonPress-1>", self.on_down)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_up)
        self.canvas.bind("<Configure>", self._on_configure)
        self._update_state_ui()

    def set_title(self, title: str):
        self.title_label.config(text=title)

    def set_empty_action(self, text: str):
        self._empty_action = text
        self._update_state_ui()
        self.redraw()

    def _edit_clicked(self):
        if self._on_edit is not None and self._has_result:
            self._on_edit()

    def clear_result_flag(self):
        """Сбросить признаки наличия результата (без изменения изображения)."""
        self._has_result = False
        self._result_shown = False
        self._edited = False
        self._update_state_ui()

    def set_gate_result(self, result):
        """Сохранить результат фильтра «глаз/не глаз + качество» и обновить баннер."""
        self._gate_result = result
        self._update_state_ui()
        self.redraw()

    def _gate_status(self):
        return (self._gate_result or {}).get("status", "ok")

    def _gate_short(self):
        return (self._gate_result or {}).get("short", "")

    def _sync_banner(self):
        g = self._gate_result
        show = (self.bgr_original is not None and g is not None and
                not self._result_shown and g.get("status") in ("rejected", "limited"))
        if not show:
            self.banner.pack_forget()
            return
        if g["status"] == "rejected":
            bg, border, fg = COLOR_BAD_BG, COLOR_BAD_BORDER, COLOR_BAD
        else:
            bg, border, fg = COLOR_WARN_BG, COLOR_WARN_BORDER, COLOR_WARN
        self.banner.configure(bg=bg, highlightbackground=border)
        self.banner_title.configure(text=g.get("title", ""), bg=bg, fg=fg)
        self.banner_msg.configure(text=g.get("message", ""), bg=bg, fg=COLOR_TEXT)
        # вставляем баннер между заголовком и canvas, не перекрывая снимок
        self.banner.pack(fill="x", padx=12, pady=(6, 0), before=self.canvas)

    def _update_state_ui(self):
        """Обновить бейдж, подсказку, курсор и баннер по состоянию снимка."""
        gate = self._gate_status()
        short = self._gate_short()
        if self.bgr_original is None:
            self.badge_label.config(text="не загружен", bg="#EEF2F6", fg=COLOR_MUTED)
            self.hint_label.config(text=self._empty_action)
            self.canvas.config(cursor="arrow")
        elif gate == "rejected":
            self.badge_label.config(text="снимок не подходит", bg=COLOR_BAD_BG, fg=COLOR_BAD)
            self.hint_label.config(text=f"Снимок не подходит: {short}. Загрузите другой снимок.")
            self.canvas.config(cursor="arrow")
        elif self._result_shown:
            if self._edited:
                self.badge_label.config(text="правка врача", bg="#EAF2FB", fg=COLOR_ACCENT)
                hint = "Маска скорректирована врачом. Красным — итоговая область, жёлтым — ROI."
            else:
                self.badge_label.config(text="анализ выполнен", bg=COLOR_GOOD_BG, fg=COLOR_GOOD)
                if self._result_has_mask:
                    hint = "Красным выделена область помутнения, жёлтым — область интереса."
                else:
                    hint = "Помутнение не обнаружено. Жёлтым показана область интереса."
            self.hint_label.config(text=hint)
            self.canvas.config(cursor="crosshair")
        elif self.roi_circle_orig is not None:
            self.badge_label.config(text="ROI выбран", bg=COLOR_GOOD_BG, fg=COLOR_GOOD)
            hint = "Область интереса выбрана. Чтобы изменить её, обведите роговицу заново."
            if gate == "limited":
                hint = f"Область интереса выбрана. Качество снижено: {short}; оценка будет ограниченной."
            self.hint_label.config(text=hint)
            self.canvas.config(cursor="crosshair")
        elif gate == "limited":
            self.badge_label.config(text="качество снижено", bg=COLOR_WARN_BG, fg=COLOR_WARN)
            hint = self._hint_override or "Обведите роговицу: зажмите левую кнопку мыши в центре и потяните до её края."
            self.hint_label.config(text=hint)
            self.canvas.config(cursor="crosshair")
        else:
            self.badge_label.config(text="обведите роговицу", bg=COLOR_WARN_BG, fg=COLOR_WARN)
            hint = self._hint_override or "Обведите роговицу: зажмите левую кнопку мыши в центре и потяните до её края."
            self.hint_label.config(text=hint)
            self.canvas.config(cursor="crosshair")
        if self._has_result and self._on_edit is not None and self.bgr_original is not None:
            if not self.edit_btn.winfo_ismapped():
                self.edit_btn.pack(side="right", padx=(0, 8))
        else:
            self.edit_btn.pack_forget()
        self._sync_banner()

    def _on_configure(self, event=None):
        """Дебаунс: перерисовываем не чаще раза в 100 мс."""
        if self._redraw_after_id is not None:
            try:
                self.after_cancel(self._redraw_after_id)
            except Exception:
                pass
        self._redraw_after_id = self.after(100, self._do_redraw)

    def _do_redraw(self):
        self._redraw_after_id = None
        self.redraw()

    def set_image_pil(self, pil_img: Image.Image):
        self.pil_original = pil_img.copy().convert("RGB")
        self.bgr_original = pil_to_bgr(self.pil_original)
        self.pil_shown = self.pil_original.copy()
        # При новой загрузке ROI начинаем заново
        self.roi_circle_orig = None
        self._center_orig = None
        self._dragging = False
        self._result_shown = False
        self._has_result = False
        self._edited = False
        self._hint_override = None
        self._gate_result = None
        self._update_state_ui()
        self.redraw()

    def show_bgr(self, bgr_to_show: np.ndarray):
        self.pil_shown = bgr_to_pil(bgr_to_show)
        self.redraw()

    def mark_result_done(self, has_mask: bool, edited: bool = False):
        self._result_shown = True
        self._has_result = True
        self._result_has_mask = bool(has_mask)
        self._edited = bool(edited)
        self._update_state_ui()

    def reset_view_to_original(self):
        if self.pil_original is not None:
            self.pil_shown = self.pil_original.copy()
            self._result_shown = False
            self._update_state_ui()
            self.redraw()

    def reset_roi(self):
        self.roi_circle_orig = None
        self._center_orig = None
        self._dragging = False
        self._result_shown = False
        self._has_result = False
        self._edited = False
        self._hint_override = None
        self._update_state_ui()
        self.redraw()

    def reset(self):
        """Полностью очистить панель (снимок, ROI, результат)."""
        self.pil_original = None
        self.bgr_original = None
        self.pil_shown = None
        self.tk_img = None
        self.roi_circle_orig = None
        self._center_orig = None
        self._dragging = False
        self._oval_id = None
        self._result_shown = False
        self._has_result = False
        self._edited = False
        self._hint_override = None
        self._gate_result = None
        self._update_state_ui()
        self.redraw()

    def get_roi_mask(self):
        if self.bgr_original is None:
            return None
        h, w = self.bgr_original.shape[:2]
        return roi_circle_to_mask(h, w, self.roi_circle_orig)

    def redraw(self):
        self.canvas.delete("all")
        cw = max(self.canvas.winfo_width(), 20)
        ch = max(self.canvas.winfo_height(), 20)

        if self.pil_shown is None:
            # Аккуратная заглушка вместо пустого белого поля
            cx, cy = cw // 2, ch // 2
            self.canvas.create_oval(cx - 24, cy - 58, cx + 24, cy - 10, outline="#CBD5E1", width=2)
            self.canvas.create_oval(cx - 9, cy - 43, cx + 9, cy - 25, outline="#CBD5E1", width=2)
            self.canvas.create_text(cx, cy + 6, text="Снимок не загружен",
                                    font=(FONT, 11, "bold"), fill="#64748B")
            self.canvas.create_text(cx, cy + 28, text=self._empty_action,
                                    font=(FONT, 9), fill="#94A3B8")
            return

        # Подгоняем изображение под размеры Canvas
        ow, oh = self.pil_shown.size
        scale = min(cw / ow, ch / oh)
        scale = min(scale, 1.0)
        self.display_scale = scale
        dw, dh = int(ow * scale), int(oh * scale)
        img_disp = self.pil_shown.resize((dw, dh), Image.Resampling.LANCZOS)
        # Центрируем изображение внутри области показа
        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self.display_offset = (ox, oy)
        self.tk_img = ImageTk.PhotoImage(img_disp)
        self.canvas.create_image(ox, oy, anchor="nw", image=self.tk_img)
        # Рисовка круга поверх ROI
        if self.roi_circle_orig is not None:
            cx, cy, r = self.roi_circle_orig
            dcx, dcy = self.orig_to_disp(cx, cy)
            dr = int(r * self.display_scale)
            self.canvas.create_oval(dcx - dr, dcy - dr, dcx + dr, dcy + dr,
                                    outline="#FFD600", width=3)
            self.canvas.create_oval(dcx - 3, dcy - 3, dcx + 3, dcy + 3,
                                    fill="#FFD600", outline="#8A6D00")

    def orig_to_disp(self, x, y):
        ox, oy = self.display_offset
        return ox + int(x * self.display_scale), oy + int(y * self.display_scale)

    def disp_to_orig(self, x, y):
        ox, oy = self.display_offset
        x = (x - ox) / max(self.display_scale, 1e-9)
        y = (y - oy) / max(self.display_scale, 1e-9)
        if self.bgr_original is not None:
            h, w = self.bgr_original.shape[:2]
            x = float(np.clip(x, 0, w - 1))
            y = float(np.clip(y, 0, h - 1))
        return int(x), int(y)

    # Запомнили центр ROI
    def on_down(self, event):
        if self.bgr_original is None or self._gate_status() == "rejected":
            return
        cx, cy = self.disp_to_orig(event.x, event.y)
        self._center_orig = (cx, cy)
        self._dragging = True
        self._oval_id = None
        self._hint_override = None
        self._result_shown = False
        self._has_result = False
        self._edited = False

    def on_drag(self, event):
        if not self._dragging or self.bgr_original is None or self._center_orig is None:
            return
        cx, cy = self._center_orig
        ox, oy = self.disp_to_orig(event.x, event.y)
        r = int(((ox - cx) ** 2 + (oy - cy) ** 2) ** 0.5)
        dcx, dcy = self.orig_to_disp(cx, cy)
        dr = int(r * self.display_scale)
        if self._oval_id is not None:
            self.canvas.delete(self._oval_id)
        self._oval_id = self.canvas.create_oval(dcx - dr, dcy - dr, dcx + dr, dcy + dr,
                                                outline="#FFD600", width=3)

    def on_up(self, event):
        if not self._dragging or self.bgr_original is None or self._center_orig is None:
            return
        cx, cy = self._center_orig
        ox, oy = self.disp_to_orig(event.x, event.y)
        r = int(((ox - cx) ** 2 + (oy - cy) ** 2) ** 0.5)
        self._dragging = False
        self._center_orig = None
        # Если радиус слишком маленький — считаем, что ROI не выделен
        if r < 10:
            self.roi_circle_orig = None
            self._hint_override = "Круг получился слишком маленьким — обведите роговицу ещё раз."
        else:
            self.roi_circle_orig = (cx, cy, r)
            self._hint_override = None
        self._result_shown = False
        self._update_state_ui()
        self.redraw()


# ===== Главное окно =====
class EyeComparisonApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Анализ помутнения роговицы")
        self.root.geometry("1480x800")
        self.root.minsize(1180, 700)
        self.root.configure(bg=COLOR_BG)

        # Режим: одиночный анализ или сравнение до/после
        self.single_mode = tk.BooleanVar(value=False)
        self.details_visible = False
        self._busy = False

        # Хранение загруженных изображений
        self.before_pil = None
        self.after_pil = None
        self.before_name = ""
        self.after_name = ""
        self.before_gate = None
        self.after_gate = None
        self.before_result = None
        self.after_result = None
        self.current_limitations = []

        # Загрузка модели сегментации
        self.unet_model, self.unet_device, msg = load_unet_model(MODEL_PATH)
        self.unet_status_msg = msg
        # Фильтр входных снимков: YuNet (лица) + MobileNetV2 (глаз/не глаз) + качество
        self.eye_gate = self._load_eye_gate()

        # Создание интерфейса
        self.create_widgets()
        self.update_mode()
        if self.unet_model is None:
            messagebox.showwarning("Модель не загружена", self.unet_status_msg)

    def _load_eye_gate(self):
        try:
            model_path = find_resource_path("eye_gate_mobilenet_v2.pt")
            yunet_path = find_resource_path("face_detection_yunet_2023mar.onnx")
            meta_path = find_resource_path("eye_gate_meta.json")
            if not model_path:
                return None
            return EyeGate(model_path, yunet_path or None, meta_path or None, device="cpu")
        except Exception as e:
            print("Фильтр снимков недоступен:", e)
            return None

    def _default_gate_ok(self):
        return {"status": "ok", "code": "ok", "title": "Снимок пригоден", "message": "",
                "short": "", "reasons": [], "face": False, "p_eye": None, "threshold": None,
                "quality": {}}

    def _gate_for_log(self, which):
        return self.before_gate if which == "before" else self.after_gate

    def _gate_report_line(self, label, gate):
        if not gate:
            return f"{label}: проверка недоступна"
        q = gate.get("quality") or {}
        p = gate.get("p_eye")
        p_txt = "—" if p is None else f"{p:.2f}"
        sh = q.get("sharpness", "—")
        if gate.get("status") == "ok":
            return f"{label}: пригоден (p_глаз={p_txt}, резкость={sh})"
        if gate.get("status") == "rejected":
            return f"{label}: отклонён — {gate.get('short', '')} (p_глаз={p_txt}, резкость={sh})"
        return f"{label}: ограниченная оценка — {gate.get('short', '')} (p_глаз={p_txt}, резкость={sh})"

    # ---------- Вспомогательные методы ----------
    def _device_display(self) -> str:
        s = str(self.unet_device or "").lower()
        if "privateuse" in s or "dml" in s:
            return "DirectML (GPU)"
        if "cuda" in s:
            return "CUDA (GPU)"
        if s == "cpu":
            return "CPU"
        return str(self.unet_device or "—")

    def _make_metric_box(self, parent, column: int):
        parent.grid_columnconfigure(column, weight=1, uniform="metric")
        box = tk.Frame(parent, bg="#F8FAFC", highlightbackground=COLOR_BORDER,
                       highlightthickness=1, bd=0)
        box.grid(row=0, column=column, sticky="nsew",
                 padx=(0 if column == 0 else 4, 0 if column == 2 else 4))
        title = tk.Label(box, text="", font=(FONT, 8, "bold"), bg="#F8FAFC", fg=COLOR_MUTED)
        title.pack(anchor="center", pady=(6, 0))
        value = tk.Label(box, text="—", font=(FONT, 12, "bold"), bg="#F8FAFC", fg=COLOR_TEXT)
        value.pack(anchor="center", pady=(1, 0))
        sub = tk.Label(box, text="", font=(FONT, 8), bg="#F8FAFC", fg=COLOR_MUTED)
        sub.pack(anchor="center", pady=(0, 6))
        return {"box": box, "title": title, "value": value, "sub": sub}

    def _set_metric(self, metric, title: str, value: str, sub: str, value_color: str):
        metric["title"].config(text=title)
        metric["value"].config(text=value, fg=value_color)
        metric["sub"].config(text=sub)

    def _show_result(self, single: bool):
        self.empty_state.pack_forget()
        if not self.result_frame.winfo_ismapped():
            self.result_frame.pack(fill="both", expand=True)
        if single:
            self.metrics_frame.pack_forget()
        else:
            # Карточки ДО / ПОСЛЕ / ИЗМЕНЕНИЕ всегда сразу под вердиктом
            self.metrics_frame.pack_forget()
            self.metrics_frame.pack(fill="x", padx=16, pady=(0, 8), before=self.save_row)

    def _clear_results(self):
        self.results_text.config(state="normal")
        self.results_text.delete("1.0", "end")
        self.results_text.config(state="disabled")
        self.details_visible = False
        self.btn_details.config(text="Показать подробности  ▾")
        self.details_frame.pack_forget()
        self.limit_note.pack_forget()
        self.edit_note.pack_forget()
        self.current_limitations = []
        self.before_result = None
        self.after_result = None
        self.before_panel.clear_result_flag()
        self.after_panel.clear_result_flag()
        self.result_frame.pack_forget()
        if not self.empty_state.winfo_ismapped():
            self.empty_state.pack(fill="both", expand=True)

    def _show_notes(self, limitations, edit_text=""):
        """Показать под вердиктом пометки об ограничении качества и ручной правке."""
        self.limit_note.pack_forget()
        self.edit_note.pack_forget()
        anchor = self.verdict_card
        if limitations:
            self.limit_note.config(text="Оценка ограничена: " + "; ".join(limitations) + ".")
            self.limit_note.pack(fill="x", padx=16, pady=(0, 8), after=anchor)
            anchor = self.limit_note
        if edit_text:
            self.edit_note.config(text=edit_text)
            self.edit_note.pack(fill="x", padx=16, pady=(0, 8), after=anchor)

    def _write_results(self, text: str):
        self.results_text.config(state="normal")
        self.results_text.delete("1.0", "end")
        self.results_text.insert("1.0", text)
        self.results_text.config(state="disabled")
        self.results_text.yview_moveto(0)

    def _set_verdict(self, percent: float, context: str):
        verdict_text, _ = verdict_from_percent(percent)
        fg, bg, border = verdict_palette(verdict_text)
        self.verdict_card.config(bg=bg, highlightbackground=border)
        self.verdict_context.config(text=context, bg=bg, fg=fg)
        self.verdict_label.config(text=verdict_text, bg=bg, fg=fg)
        self.verdict_percent.config(text=f"{percent:.2f}%", bg=bg, fg=fg)
        self.verdict_caption.config(text="доля площади области интереса", bg=bg, fg="#475569")

    def set_status(self, text: str, kind: str = "info"):
        self.status_var.set(text)
        colors = {"info": COLOR_ACCENT, "ok": "#2E7D32", "warn": COLOR_WARN, "error": COLOR_BAD}
        self.status_dot.config(fg=colors.get(kind, COLOR_ACCENT))

    def _make_top_badge(self, parent):
        if self.unet_model is None:
            text, bg, fg = "●  Модель не загружена", COLOR_BAD_BG, COLOR_BAD
        else:
            text, bg, fg = f"●  Модель готова · {self._device_display()}", COLOR_GOOD_BG, COLOR_GOOD
        badge = tk.Label(parent, text=text, font=(FONT, 9), bg=bg, fg=fg, padx=10, pady=4)
        filter_txt = "YuNet + MobileNetV2" if getattr(self, "eye_gate", None) is not None else "недоступен"
        ToolTip(
            badge,
            f"Модель: ResNet18 U-Net\nУстройство: {self._device_display()}\n"
            f"Файл: {os.path.basename(MODEL_PATH)}\n"
            f"Проверка снимка: {filter_txt}\nАнализ выполняется локально.",
        )
        return badge

    # ---------- Построение интерфейса ----------
    def create_widgets(self):
        # ===== Шапка =====
        header = tk.Frame(self.root, bg=COLOR_WHITE)
        header.pack(fill="x")
        header_inner = tk.Frame(header, bg=COLOR_WHITE)
        header_inner.pack(fill="x", padx=18, pady=(12, 10))

        title_block = tk.Frame(header_inner, bg=COLOR_WHITE)
        title_block.pack(side="left", fill="x", expand=True)
        tk.Label(title_block, text="Анализ помутнения роговицы", font=(FONT, 16, "bold"),
                 bg=COLOR_WHITE, fg=COLOR_TEXT).pack(anchor="w")
        tk.Label(title_block, text="Оценка площади помутнения по фотоснимку глаза · сравнение ДО и ПОСЛЕ",
                 font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(anchor="w", pady=(2, 0))

        header_right = tk.Frame(header_inner, bg=COLOR_WHITE)
        header_right.pack(side="right")
        self.btn_help = AppButton(header_right, text="Справка", command=self.show_help, kind="ghost")
        self.btn_help.pack(side="right", padx=(10, 0))
        self.model_badge = self._make_top_badge(header_right)
        self.model_badge.pack(side="right")

        tk.Frame(self.root, bg=COLOR_BORDER, height=1).pack(fill="x")

        # ===== Панель действий =====
        toolbar_wrap = tk.Frame(self.root, bg=COLOR_BG)
        toolbar_wrap.pack(fill="x", padx=16, pady=(12, 0))
        toolbar = tk.Frame(toolbar_wrap, bg=COLOR_WHITE, highlightbackground=COLOR_BORDER,
                           highlightthickness=1, bd=0)
        toolbar.pack(fill="x")

        row1 = tk.Frame(toolbar, bg=COLOR_WHITE)
        row1.pack(fill="x", padx=14, pady=(11, 7))
        self.btn_before = AppButton(row1, text="Загрузить ДО",
                                    command=lambda: self.load_image("before"), kind="secondary")
        self.btn_before.pack(side="left", padx=(0, 8))
        self.btn_after = AppButton(row1, text="Загрузить ПОСЛЕ",
                                   command=lambda: self.load_image("after"), kind="secondary")
        self.btn_after.pack(side="left", padx=(0, 12))
        self.btn_run = AppButton(row1, text="Анализировать", command=self.run_analysis, kind="primary")
        self.btn_run.pack(side="left")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Mode.TCheckbutton", background=COLOR_WHITE, foreground=COLOR_TEXT,
            font=(FONT, 10), focuscolor=COLOR_WHITE, padding=(4, 2),
            indicatorbackground=COLOR_WHITE, indicatorforeground=COLOR_ACCENT,
        )
        style.map(
            "Mode.TCheckbutton",
            background=[("active", COLOR_WHITE)],
            indicatorbackground=[("selected", COLOR_ACCENT), ("!selected", COLOR_WHITE)],
        )
        self.mode_check = ttk.Checkbutton(
            row1, text="Одиночный анализ", variable=self.single_mode,
            command=self.update_mode, style="Mode.TCheckbutton", cursor="hand2",
        )
        self.mode_check.pack(side="right", padx=(8, 0))

        tk.Frame(toolbar, bg="#EEF2F6", height=1).pack(fill="x", padx=14)

        row2 = tk.Frame(toolbar, bg=COLOR_WHITE)
        row2.pack(fill="x", padx=14, pady=(6, 9))
        tk.Label(row2, text="Совет: обводите роговицу по краю радужки, не захватывая склеру и веки.",
                 font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(side="left")

        tools = [
            ("Сбросить всё", self.reset_all),
            ("Показать исходник", self.reset_view),
            ("Сброс ROI", self.reset_roi),
        ]
        for text, cmd in tools:
            btn = AppButton(row2, text=text, command=cmd, kind="soft",
                            font=(FONT, 9), padx=11, pady=5)
            btn.pack(side="right", padx=(6, 0))
        self.btn_reset_roi = row2.winfo_children()[-1]
        self.btn_reset_view = row2.winfo_children()[-2]
        self.btn_reset_all = row2.winfo_children()[-3]

        # ===== Подсказка по шагам =====
        self.hint_bar = tk.Frame(self.root, bg=COLOR_ACCENT_SOFT)
        self.hint_bar.pack(fill="x", padx=16, pady=(8, 0))
        self.hint_label = tk.Label(self.hint_bar, text="", font=(FONT, 9),
                                   bg=COLOR_ACCENT_SOFT, fg="#1F3A5F", anchor="w",
                                   justify="left", padx=12, pady=6)
        self.hint_label.pack(fill="x")
        self.hint_bar.bind("<Configure>",
                           lambda e: self.hint_label.configure(wraplength=max(400, e.width - 24)))

        # ===== Статус-бар =====
        status_bar = tk.Frame(self.root, bg=COLOR_WHITE, highlightbackground=COLOR_BORDER,
                              highlightthickness=1, bd=0)
        status_bar.pack(side="bottom", fill="x")
        self.status_var = tk.StringVar(value="Готово. Загрузите снимки.")
        self.status_dot = tk.Label(status_bar, text="●", font=(FONT, 9),
                                   bg=COLOR_WHITE, fg=COLOR_ACCENT)
        self.status_dot.pack(side="left", padx=(14, 4), pady=5)
        tk.Label(status_bar, textvariable=self.status_var, font=(FONT, 9),
                 bg=COLOR_WHITE, fg=COLOR_TEXT, anchor="w").pack(side="left", pady=5)
        tk.Label(status_bar, text="Данные обрабатываются локально · без отправки в сеть",
                 font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED).pack(side="right",
                                                                       padx=14, pady=5)

        # ===== Основная область =====
        main = tk.Frame(self.root, bg=COLOR_BG)
        main.pack(fill="both", expand=True, padx=16, pady=(10, 10))
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, minsize=390, weight=0)

        left = tk.Frame(main, bg=COLOR_BG)
        left.grid(row=0, column=0, sticky="nsew")
        self.before_panel = ImagePanel(left, "Снимок ДО", "Нажмите «Загрузить ДО»",
                                       on_edit=lambda: self.open_mask_editor("before"))
        self.before_panel.pack(fill="both", expand=True, pady=(0, 6))
        self.after_panel = ImagePanel(left, "Снимок ПОСЛЕ", "Нажмите «Загрузить ПОСЛЕ»",
                                      on_edit=lambda: self.open_mask_editor("after"))
        self.after_panel.pack(fill="both", expand=True, pady=(6, 0))

        # ===== Правая панель результатов =====
        right = tk.Frame(main, bg=COLOR_WHITE, highlightbackground=COLOR_BORDER,
                         highlightthickness=1, bd=0)
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        self.right_panel = right

        right_header = tk.Frame(right, bg=COLOR_WHITE)
        right_header.pack(fill="x", padx=16, pady=(13, 4))
        tk.Label(right_header, text="Результат анализа", font=(FONT, 12, "bold"),
                 bg=COLOR_WHITE, fg=COLOR_TEXT).pack(side="left")

        # Дисклеймер всегда внизу правой панели
        tk.Label(right, text=DISCLAIMER_TEXT, font=(FONT, 8), bg=COLOR_WHITE,
                 fg=COLOR_MUTED, wraplength=340, justify="left").pack(
            side="bottom", fill="x", padx=16, pady=(6, 12))

        self.right_body = tk.Frame(right, bg=COLOR_WHITE)
        self.right_body.pack(fill="both", expand=True, padx=0, pady=0)

        # --- Пустое состояние ---
        self.empty_state = tk.Frame(self.right_body, bg=COLOR_WHITE)
        empty_inner = tk.Frame(self.empty_state, bg=COLOR_WHITE)
        empty_inner.pack(expand=True, pady=(20, 20))
        icon = tk.Canvas(empty_inner, width=72, height=72, bg=COLOR_WHITE,
                         highlightthickness=0, bd=0)
        icon.pack()
        icon.create_oval(10, 18, 62, 54, outline="#CBD5E1", width=2)
        icon.create_oval(27, 27, 45, 45, outline="#CBD5E1", width=2)
        icon.create_oval(33, 33, 39, 39, fill="#CBD5E1", outline="")
        tk.Label(empty_inner, text="Здесь появится результат", font=(FONT, 11, "bold"),
                 bg=COLOR_WHITE, fg=COLOR_TEXT).pack(pady=(8, 4))
        self.empty_steps_label = tk.Label(
            empty_inner,
            text="1. Загрузите снимки\n2. Обведите роговицу на каждом снимке\n3. Нажмите «Анализировать»",
            font=(FONT, 9), bg=COLOR_WHITE, fg=COLOR_MUTED, justify="center",
        )
        self.empty_steps_label.pack()

        # --- Результат ---
        self.result_frame = tk.Frame(self.right_body, bg=COLOR_WHITE)

        self.verdict_card = tk.Frame(self.result_frame, bg="#F1F5F9",
                                     highlightbackground=COLOR_BORDER, highlightthickness=1, bd=0)
        self.verdict_card.pack(fill="x", padx=16, pady=(6, 10))
        self.verdict_context = tk.Label(self.verdict_card, text="", font=(FONT, 9),
                                        bg="#F1F5F9", fg=COLOR_MUTED)
        self.verdict_context.pack(pady=(9, 0))
        self.verdict_label = tk.Label(self.verdict_card, text="", font=(FONT, 16, "bold"),
                                      bg="#F1F5F9", fg=COLOR_TEXT, wraplength=320, justify="center")
        self.verdict_label.pack(padx=12)
        self.verdict_percent = tk.Label(self.verdict_card, text="", font=(FONT, 28, "bold"),
                                        bg="#F1F5F9", fg=COLOR_TEXT)
        self.verdict_percent.pack(pady=(0, 0))
        self.verdict_caption = tk.Label(self.verdict_card, text="", font=(FONT, 8),
                                        bg="#F1F5F9", fg="#475569")
        self.verdict_caption.pack(pady=(0, 9))

        self.limit_note = tk.Label(
            self.result_frame, text="", font=(FONT, 9), bg=COLOR_WARN_BG, fg=COLOR_WARN,
            wraplength=330, justify="left", padx=10, pady=6,
            highlightbackground=COLOR_WARN_BORDER, highlightthickness=1,
        )
        self.edit_note = tk.Label(
            self.result_frame, text="", font=(FONT, 9), bg="#EAF2FB", fg="#1F3A5F",
            wraplength=330, justify="left", padx=10, pady=6,
            highlightbackground="#B9C9DA", highlightthickness=1,
        )

        self.metrics_frame = tk.Frame(self.result_frame, bg=COLOR_WHITE)
        self.metric_before = self._make_metric_box(self.metrics_frame, 0)
        self.metric_after = self._make_metric_box(self.metrics_frame, 1)
        self.metric_change = self._make_metric_box(self.metrics_frame, 2)

        save_row = tk.Frame(self.result_frame, bg=COLOR_WHITE)
        save_row.pack(fill="x", padx=16, pady=(0, 2))
        self.save_row = save_row
        self.btn_save_report = AppButton(save_row, text="Сохранить отчёт", command=self.save_report,
                                         kind="secondary", font=(FONT, 9, "bold"), padx=12, pady=7)
        self.btn_save_report.pack(fill="x")

        self.btn_details = AppButton(self.result_frame, text="Показать подробности  ▾",
                                     command=self.toggle_details, kind="ghost",
                                     font=(FONT, 9), padx=8, pady=4, anchor="w")
        self.btn_details.pack(fill="x", padx=10, pady=(4, 0))

        self.details_frame = tk.Frame(self.result_frame, bg="#F8FAFC",
                                      highlightbackground=COLOR_BORDER, highlightthickness=1, bd=0)
        self.results_text = tk.Text(self.details_frame, height=8, wrap="word", bg="#F8FAFC",
                                    fg="#334155", font=(FONT, 9), relief="flat", bd=0,
                                    highlightthickness=0, padx=8, pady=6, state="disabled")
        self.results_text.pack(side="left", fill="both", expand=True)
        text_scroll = tk.Scrollbar(self.details_frame, orient="vertical", command=self.results_text.yview)
        text_scroll.pack(side="right", fill="y")
        self.results_text.configure(yscrollcommand=text_scroll.set)

        # Список кнопок для блокировки во время анализа
        self._lockable_buttons = [
            self.btn_before, self.btn_after, self.btn_run, self.btn_help,
            self.btn_reset_roi, self.btn_reset_view, self.btn_reset_all,
            self.btn_save_report, self.before_panel.edit_btn, self.after_panel.edit_btn,
        ]

    # ---------- Режимы и сброс ----------
    def update_mode(self):
        if self.single_mode.get():
            self.after_panel.pack_forget()
            self.before_panel.set_title("Снимок")
            self.before_panel.set_empty_action("Нажмите «Загрузить снимок»")
            self.btn_before.config(text="Загрузить снимок")
            self.btn_run.config(text="Анализировать")
            self.btn_after.set_enabled(False)
            self.hint_label.config(
                text="Порядок работы:  1. Загрузите снимок.   "
                     "2. Обведите роговицу: зажмите левую кнопку мыши в центре и потяните до её края.   "
                     "3. Нажмите «Анализировать»."
            )
            self.set_status("Одиночный анализ. Загрузите снимок и обведите роговицу.", "info")
        else:
            if not self.after_panel.winfo_ismapped():
                self.after_panel.pack(fill="both", expand=True, pady=(6, 0))
            self.before_panel.set_title("Снимок ДО")
            self.before_panel.set_empty_action("Нажмите «Загрузить ДО»")
            self.btn_before.config(text="Загрузить ДО")
            self.btn_run.config(text="Анализировать")
            self.btn_after.set_enabled(True)
            self.hint_label.config(
                text="Порядок работы:  1. Загрузите снимки ДО и ПОСЛЕ.   "
                     "2. На каждом снимке обведите роговицу: зажмите левую кнопку мыши в центре и потяните до её края.   "
                     "3. Нажмите «Анализировать»."
            )
            self.set_status("Сравнение ДО/ПОСЛЕ. Загрузите оба снимка и обведите роговицу.", "info")
        # Очистить результаты при смене режима (исходные снимки и ROI сохраняются)
        self._clear_results()
        self.before_panel.reset_view_to_original()
        self.after_panel.reset_view_to_original()
        if self.single_mode.get():
            self.empty_steps_label.config(
                text="1. Загрузите снимок\n2. Обведите роговицу\n3. Нажмите «Анализировать»")
        else:
            self.empty_steps_label.config(
                text="1. Загрузите снимки\n2. Обведите роговицу на каждом снимке\n3. Нажмите «Анализировать»")

    def reset_roi(self):
        self.before_panel.reset_roi()
        self.after_panel.reset_roi()
        self._clear_results()
        self.set_status("Область интереса сброшена. Обведите роговицу заново.", "info")

    def reset_view(self):
        self.before_panel.reset_view_to_original()
        self.after_panel.reset_view_to_original()
        self.set_status("Показаны исходные снимки. Область интереса сохранена.", "info")

    def reset_all(self):
        """Сбросить всё: снимки, ROI, результаты."""
        self.before_pil = None
        self.after_pil = None
        self.before_name = ""
        self.after_name = ""
        self.before_gate = None
        self.after_gate = None
        self.before_panel.reset()
        self.after_panel.reset()
        self._clear_results()
        self.set_status("Всё сброшено. Загрузите снимки.", "info")

    def toggle_details(self):
        self.details_visible = not self.details_visible
        if self.details_visible:
            self.details_frame.pack(fill="both", expand=True, padx=16, pady=(4, 0))
            self.btn_details.config(text="Скрыть подробности  ▴")
        else:
            self.details_frame.pack_forget()
            self.btn_details.config(text="Показать подробности  ▾")

    # ---------- Справка и отчёт ----------
    def show_help(self):
        """Понятная справка для врача."""
        win = tk.Toplevel(self.root)
        win.title("Справка — анализ помутнения роговицы")
        win.configure(bg=COLOR_WHITE)
        win.resizable(False, False)
        win.transient(self.root)
        win.grab_set()

        tk.Label(win, text="Как работать с программой", font=(FONT, 15, "bold"),
                 bg=COLOR_WHITE, fg=COLOR_TEXT).pack(anchor="w", padx=22, pady=(18, 4))
        tk.Label(win, text="Краткая инструкция и ограничения метода", font=(FONT, 9),
                 bg=COLOR_WHITE, fg=COLOR_MUTED).pack(anchor="w", padx=22, pady=(0, 10))

        body = tk.Frame(win, bg="#F8FAFC", highlightbackground=COLOR_BORDER,
                        highlightthickness=1, bd=0)
        body.pack(fill="both", expand=True, padx=22, pady=(0, 12))
        help_text = tk.Text(body, width=72, height=24, wrap="word", bg="#F8FAFC",
                            fg="#334155", font=(FONT, 10), relief="flat", bd=0,
                            highlightthickness=0, padx=12, pady=10)
        editor = tk.Scrollbar(body, orient="vertical", command=help_text.yview)
        help_text.pack(side="left", fill="both", expand=True)
        editor.pack(side="right", fill="y")
        help_text.configure(yscrollcommand=editor.set)

        help_content = (
            "КАК РАБОТАТЬ\n"
            "1. Нажмите «Загрузить ДО» и выберите исходный снимок.\n"
            "2. Нажмите «Загрузить ПОСЛЕ» и выберите снимок после вмешательства.\n"
            "   Для оценки одного снимка отметьте «Одиночный анализ».\n"
            "3. На каждом снимке обведите роговицу: зажмите левую кнопку мыши\n"
            "   в центре роговицы, потяните до её края и отпустите. Жёлтый круг —\n"
            "   область интереса (ROI), по которой считается результат.\n"
            "4. Нажмите «Анализировать». Красным на снимках будет выделена\n"
            "   найденная область помутнения.\n"
            "5. При необходимости нажмите «Сохранить отчёт».\n\n"
            "ПРОВЕРКА СНИМКА\n"
            "• YuNet исключает фотографии лица, MobileNetV2 — изображения не глаза.\n"
            "• Слишком тёмный, пересвеченный или неразличимый снимок блокируется баннером.\n"
            "• При сниженном качестве (жёлтый баннер) анализ разрешён с пометкой\n"
            "  «Оценка ограничена».\n\n"
            "ОБОЗНАЧЕНИЯ\n"
            "• Жёлтый круг — выбранная область интереса (роговица).\n"
            "• Красная область — найденное помутнение.\n"
            "• В режиме сравнения вердикт формируется по снимку ПОСЛЕ.\n"
            "• «Показать исходник» скрывает красную маску, не сбрасывая ROI.\n\n"
            "ВАЖНО ДЛЯ ИНТЕРПРЕТАЦИИ\n"
            "• Программа оценивает долю площади помутнения по фотографии\n"
            "  и не заменяет осмотр и заключение врача-офтальмолога.\n"
            "• Обязательно обводите именно роговицу, не захватывая склеру и веки:\n"
            "  это напрямую влияет на процент и вердикт.\n"
            "• Точность ниже при мелких помутнениях, нечётком снимке, бликах,\n"
            "  плохом освещении и сильном отклонении глаза от оси съёмки.\n"
            "• Пороги «Норма / Умеренное / Выраженное» являются ориентировочными.\n\n"
            f"{DISCLAIMER_TEXT}"
        )
        help_text.insert("1.0", help_content)
        help_text.config(state="disabled")

        btn_close = AppButton(win, text="Понятно", command=win.destroy, kind="primary")
        btn_close.pack(pady=(0, 18))
        win.bind("<Escape>", lambda _e: win.destroy())

        # Центрируем относительно главного окна
        win.update_idletasks()
        w, h = 620, 620
        x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - w) // 2)
        y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.wait_window()

    def save_report(self):
        """Сохранить текст отчёта в .txt."""
        text = self.results_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Сохранить отчёт", "Сначала выполните анализ — отчёт пока пуст.")
            return
        default_name = f"Отчёт_анализ_роговицы_{datetime.now():%Y-%m-%d_%H-%M}.txt"
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[("Текстовый документ", "*.txt"), ("Все файлы", "*.*")],
            title="Сохранить отчёт",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write(text + "\n")
            messagebox.showinfo("Сохранить отчёт", f"Отчёт сохранён:\n{path}")
        except Exception as e:
            messagebox.showerror("Сохранить отчёт", f"Ошибка сохранения: {e}")

    # ---------- Загрузка снимков и анализ ----------
    def load_image(self, which):
        path = filedialog.askopenfilename(
            title="Выберите снимок глаза",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Не удалось открыть снимок",
                                 f"Файл не удалось открыть:\n{os.path.basename(path)}\n\n{e}")
            return
        name = os.path.basename(path)
        bgr = pil_to_bgr(img)
        gate = self.eye_gate.evaluate(bgr) if self.eye_gate is not None else self._default_gate_ok()
        if which == "before":
            self.before_pil = img
            self.before_name = name
            self.before_gate = gate
            self.before_panel.set_image_pil(img)
            self.before_panel.set_gate_result(gate)
            who = "снимок" if self.single_mode.get() else "снимок ДО"
        else:
            self.after_pil = img
            self.after_name = name
            self.after_gate = gate
            self.after_panel.set_image_pil(img)
            self.after_panel.set_gate_result(gate)
            who = "снимок ПОСЛЕ"
        self._clear_results()
        if gate.get("status") == "rejected":
            self.set_status(f"Снимок не подходит ({who}): {gate.get('short', '')}. Загрузите другой снимок.", "error")
        elif gate.get("status") == "limited":
            self.set_status(f"Загружен {who}: {name}. Качество снижено: {gate.get('short', '')}. Оценка будет ограниченной.", "warn")
        else:
            self.set_status(f"Загружен {who}: {name}. Обведите роговицу на снимке.", "info")

    def _set_busy(self, busy: bool):
        self._busy = busy
        self.root.config(cursor="watch" if busy else "")
        for btn in self._lockable_buttons:
            if btn is self.btn_after and self.single_mode.get():
                btn.set_enabled(False)
            elif btn is self.btn_save_report:
                btn.set_enabled((not busy) and bool(self.results_text.get("1.0", "end").strip()))
            else:
                btn.set_enabled(not busy)
        if busy:
            self.mode_check.state(["disabled"])
        else:
            self.mode_check.state(["!disabled"])
        self.root.update_idletasks()

    def run_analysis(self):
        if self._busy:
            return
        if self.unet_model is None:
            messagebox.showerror("Модель не загружена",
                                 "Нейросетевая модель недоступна.\n\n" + self.unet_status_msg)
            self.set_status("Анализ невозможен: модель не загружена.", "error")
            return

        single = self.single_mode.get()
        missing_roi = []
        rejected = []
        limitations = []
        if single:
            if self.before_pil is None:
                messagebox.showwarning("Нет снимка", "Сначала загрузите снимок для анализа.")
                self.set_status("Загрузите снимок для анализа.", "warn")
                return
            if self.before_gate and self.before_gate.get("status") == "rejected":
                rejected.append(f"Снимок: {self.before_gate.get('message', '')}")
            elif self.before_gate and self.before_gate.get("status") == "limited":
                limitations.append(self.before_gate.get("short", "качество снижено"))
            if self.before_panel.roi_circle_orig is None:
                missing_roi.append("снимке")
        else:
            missing = []
            if self.before_pil is None:
                missing.append("ДО")
            if self.after_pil is None:
                missing.append("ПОСЛЕ")
            if missing:
                messagebox.showwarning("Не хватает снимков",
                                       "Загрузите оба снимка: ДО и ПОСЛЕ.\nНе загружен: " + ", ".join(missing))
                self.set_status("Загрузите оба снимка: ДО и ПОСЛЕ.", "warn")
                return
            for label, gate in (("ДО", self.before_gate), ("ПОСЛЕ", self.after_gate)):
                if gate and gate.get("status") == "rejected":
                    rejected.append(f"Снимок {label}: {gate.get('message', '')}")
                elif gate and gate.get("status") == "limited":
                    limitations.append(f"{label}: {gate.get('short', 'качество снижено')}")
            if self.before_panel.roi_circle_orig is None:
                missing_roi.append("ДО")
            if self.after_panel.roi_circle_orig is None:
                missing_roi.append("ПОСЛЕ")

        if rejected:
            messagebox.showwarning("Снимок не подходит для анализа", "\n\n".join(rejected))
            self.set_status("Анализ заблокирован: снимок не распознан как пригодный.", "warn")
            return
        self.current_limitations = limitations

        if missing_roi:
            if single:
                text = ("Роговица не обведена.\n\n"
                        "Для точного анализа зажмите левую кнопку мыши в центре роговицы и потяните до её края.\n\n"
                        "Продолжить анализ всего снимка?")
            elif len(missing_roi) == 1:
                text = (f"Роговица не обведена на снимке {missing_roi[0]}.\n\n"
                        "Сравнение может быть неточным. Продолжить без области интереса?")
            else:
                text = ("Роговица не обведена.\n\n"
                        "Для точного анализа обведите роговицу на обоих снимках.\n"
                        "Продолжить анализ всего снимка?")
            if not messagebox.askyesno("Область интереса не выбрана", text,
                                       icon="warning", default="no"):
                self.set_status("Анализ отменён. Обведите роговицу и повторите.", "warn")
                return

        self._set_busy(True)
        try:
            self.set_status("Идёт анализ…", "info")
            self.root.update_idletasks()
            if single:
                self.run_single()
            else:
                self.run_compare()
            if self.current_limitations:
                self.set_status("Анализ завершён с ограничением: " + "; ".join(self.current_limitations) + ".", "warn")
            else:
                self.set_status("Анализ завершён. При необходимости сохраните отчёт.", "ok")
        except Exception as e:
            import traceback
            messagebox.showerror("Ошибка при анализе", f"{e}\n\n{traceback.format_exc()}")
            self.set_status("Ошибка анализа.", "error")
        finally:
            self._set_busy(False)

    def _analyze_one(self, bgr: np.ndarray, roi_mask255: np.ndarray):
        if self.unet_model is None:
            raise RuntimeError(self.unet_status_msg)
        mask255, thr, p95, min_area = unet_predict_mask_255(self.unet_model, self.unet_device, bgr, roi_mask255)
        percent, mask_roi = compute_percent_from_mask(mask255, roi_mask255)
        # Адаптивный шумовой порог: не меньше 50 пикселей и не меньше NOISE_FLOOR_PERCENT
        roi_area = int(np.sum(roi_mask255 == 255))
        adaptive_floor = max(NOISE_FLOOR_PERCENT, 50.0 / max(roi_area, 1) * 100.0)
        if percent < adaptive_floor:
            percent = 0.0
            mask_roi[:] = 0
        roi_area = int(np.sum(roi_mask255 == 255))
        mask_area = int(np.sum(mask_roi == 255))
        info = (
            f"U-Net (порог={thr:.2f}, уверенность={p95:.2f}, мин.площадь={min_area}, "
            f"ROI={roi_area}px, маска={mask_area}px, шум.порог={adaptive_floor:.2f}%)"
        )
        return percent, mask_roi, info

    def _report_header(self, mode_title: str) -> str:
        lines = [
            "АНАЛИЗ ПОМУТНЕНИЯ РОГОВИЦЫ",
            f"Дата и время: {datetime.now():%d.%m.%Y %H:%M}",
            f"Режим: {mode_title}",
        ]
        if self.single_mode.get():
            lines.append(f"Снимок: {self.before_name or '—'}")
        else:
            lines.append(f"Снимок ДО: {self.before_name or '—'}")
            lines.append(f"Снимок ПОСЛЕ: {self.after_name or '—'}")
        lines.append("")
        lines.append("ПРОВЕРКА СНИМКОВ")
        if self.single_mode.get():
            lines.append(self._gate_report_line("Снимок", self.before_gate))
        else:
            lines.append(self._gate_report_line("ДО", self.before_gate))
            lines.append(self._gate_report_line("ПОСЛЕ", self.after_gate))
        if self.current_limitations:
            lines.append("Ограничение оценки: " + "; ".join(self.current_limitations))
        lines.append("")
        return "\n".join(lines)

    def _roi_desc(self, roi_circle):
        if roi_circle:
            return f"выбран, центр=({roi_circle[0]}, {roi_circle[1]}), радиус={roi_circle[2]}"
        return "не выбран (анализ всего снимка)"

    def _build_result(self, which):
        if which == "before":
            pil = self.before_pil
            panel = self.before_panel
            gate = self.before_gate
            name = self.before_name
        else:
            pil = self.after_pil
            panel = self.after_panel
            gate = self.after_gate
            name = self.after_name
        bgr = pil_to_bgr(pil)
        roi_mask = panel.get_roi_mask()
        roi_circle = panel.roi_circle_orig
        p, mask_roi, method_info = self._analyze_one(bgr, roi_mask)
        return {
            "bgr": bgr,
            "roi_mask": roi_mask,
            "roi_circle": roi_circle,
            "ai_mask": mask_roi.copy(),
            "final_mask": mask_roi.copy(),
            "ai_percent": float(p),
            "final_percent": float(p),
            "edited": False,
            "method_info": method_info,
            "gate": gate,
            "name": name,
        }

    def _recompute_final(self, res):
        mask = cv2.bitwise_and(res["final_mask"], res["roi_mask"])
        res["final_mask"] = mask
        pct, _ = compute_percent_from_mask(mask, res["roi_mask"])
        res["final_percent"] = float(pct)
        res["edited"] = not np.array_equal(mask, res["ai_mask"])

    def open_mask_editor(self, which):
        if self._busy:
            return
        if which == "after" and self.single_mode.get():
            return
        res = self.before_result if which == "before" else self.after_result
        if res is None:
            messagebox.showwarning("Нет результата", "Сначала выполните анализ снимка.")
            return
        if which == "before":
            label = "Снимок" if self.single_mode.get() else "Снимок ДО"
        else:
            label = "Снимок ПОСЛЕ"
        dlg = ResultMaskEditor(
            self.root, res["bgr"], res["roi_mask"], res["ai_mask"],
            res["final_mask"], res["ai_percent"],
            title=f"Уточнение маски — {label}",
        )
        self.root.wait_window(dlg)
        new_mask = dlg.result_mask
        if new_mask is None:
            return
        res["final_mask"] = new_mask
        self._recompute_final(res)
        if self.single_mode.get():
            self._render_single()
        else:
            self._render_compare()
        edited_any = bool(res["edited"])
        if self.single_mode.get():
            edited_any = edited_any
        else:
            edited_any = bool(self.before_result and self.before_result["edited"]) or bool(
                self.after_result and self.after_result["edited"])
        if edited_any:
            self.set_status("Маска скорректирована врачом. Процент и вердикт пересчитаны.", "ok")
        else:
            self.set_status("Маска возвращена к результату ИИ. Процент и вердикт пересчитаны.", "info")

    def _render_single(self):
        res = self.before_result
        if res is None:
            return
        bgr = res["bgr"]
        roi_circle = res["roi_circle"]
        mask = res["final_mask"]
        shown = overlay_mask_bgr(bgr, mask, alpha=OVERLAY_ALPHA)
        shown = draw_roi_circle(shown, roi_circle)
        self.before_panel.show_bgr(shown)
        self.before_panel.mark_result_done(bool(np.any(mask == 255)), edited=res["edited"])

        p = res["final_percent"]
        ai = res["ai_percent"]
        edited = res["edited"]
        verdict_text, _ = verdict_from_percent(p)
        roi_desc = self._roi_desc(roi_circle)
        if edited:
            edit_report = f"Ручная правка маски: выполнена (ИИ: {ai:.2f}% → врач: {p:.2f}%)\n"
            edit_note = f"Исходный результат ИИ: {ai:.2f}% → после правки врача: {p:.2f}%"
        else:
            edit_report = "Ручная правка маски: не требовалась\n"
            edit_note = ""
        report = (
            self._report_header("одиночный анализ")
            + "РЕЗУЛЬТАТ\n"
            + f"Доля помутнения: {p:.2f}%\n"
            + (f"Исходный результат ИИ: {ai:.2f}%\n" if edited else "")
            + f"Вердикт: {verdict_text}\n"
            + edit_report
            + "\nПАРАМЕТРЫ АНАЛИЗА\n"
            + f"Размер снимка: {bgr.shape[1]}x{bgr.shape[0]}\n"
            + f"Область интереса (ROI): {roi_desc}\n"
            + f"Шумовой порог: < {NOISE_FLOOR_PERCENT:.1f}% -> 0%\n"
            + f"Метод: {res['method_info']}\n"
            + f"Модель: {MODEL_PATH}\n"
            + f"Устройство: {self._device_display()} ({self.unet_device})\n"
        )
        self._write_results(report)
        self._show_result(single=True)
        self._set_verdict(p, "Вердикт по снимку" + (" · после правки врача" if edited else ""))
        self._show_notes(self.current_limitations, edit_note)

    def _render_compare(self):
        r1 = self.before_result
        r2 = self.after_result
        if r1 is None or r2 is None:
            return
        b1, b2 = r1["bgr"], r2["bgr"]
        m1, m2 = r1["final_mask"], r2["final_mask"]
        c1, c2 = r1["roi_circle"], r2["roi_circle"]

        shown1 = overlay_mask_bgr(b1, m1, alpha=OVERLAY_ALPHA)
        shown1 = draw_roi_circle(shown1, c1)
        self.before_panel.show_bgr(shown1)
        self.before_panel.mark_result_done(bool(np.any(m1 == 255)), edited=r1["edited"])
        shown2 = overlay_mask_bgr(b2, m2, alpha=OVERLAY_ALPHA)
        shown2 = draw_roi_circle(shown2, c2)
        self.after_panel.show_bgr(shown2)
        self.after_panel.mark_result_done(bool(np.any(m2 == 255)), edited=r2["edited"])

        p1, p2 = r1["final_percent"], r2["final_percent"]
        ai1, ai2 = r1["ai_percent"], r2["ai_percent"]
        e1, e2 = r1["edited"], r2["edited"]
        diff = p1 - p2  # положительная разница = помутнение уменьшилось
        verdict_text, _ = verdict_from_percent(p2)
        if diff > 0.05:
            change_text = f"уменьшение на {diff:.2f} п.п."
            change_short = f"▼ {diff:.2f} п.п."
            change_sub = "уменьшение"
            change_color = COLOR_GOOD
        elif diff < -0.05:
            change_text = f"увеличение на {abs(diff):.2f} п.п."
            change_short = f"▲ {abs(diff):.2f} п.п."
            change_sub = "увеличение"
            change_color = COLOR_BAD
        else:
            change_text = "без изменений"
            change_short = "0.00 п.п."
            change_sub = "без изменений"
            change_color = COLOR_MUTED

        roi1_desc = self._roi_desc(c1)
        roi2_desc = self._roi_desc(c2)
        do_line = f"ДО: {p1:.2f}%" + (f" (ИИ: {ai1:.2f}%, правка врача)" if e1 else "") + "\n"
        posle_line = f"ПОСЛЕ: {p2:.2f}%" + (f" (ИИ: {ai2:.2f}%, правка врача)" if e2 else "") + "\n"
        if e1 or e2:
            parts = []
            if e1:
                parts.append(f"ДО: ИИ {ai1:.2f}% → врач {p1:.2f}%")
            if e2:
                parts.append(f"ПОСЛЕ: ИИ {ai2:.2f}% → врач {p2:.2f}%")
            edit_report = "Ручная правка маски: выполнена (" + "; ".join(parts) + ")\n"
            edit_note = "Ручная правка маски — " + "; ".join(parts)
        else:
            edit_report = "Ручная правка маски: не требовалась\n"
            edit_note = ""
        report = (
            self._report_header("сравнение ДО / ПОСЛЕ")
            + "РЕЗУЛЬТАТ\n"
            + do_line
            + posle_line
            + f"Изменение (ДО − ПОСЛЕ): {change_text}\n"
            + f"Вердикт по снимку ПОСЛЕ: {verdict_text}\n"
            + edit_report
            + "\nПАРАМЕТРЫ АНАЛИЗА\n"
            + f"Размер ДО: {b1.shape[1]}x{b1.shape[0]}\n"
            + f"Размер ПОСЛЕ: {b2.shape[1]}x{b2.shape[0]}\n"
            + f"ROI ДО: {roi1_desc}\n"
            + f"ROI ПОСЛЕ: {roi2_desc}\n"
            + f"Шумовой порог: < {NOISE_FLOOR_PERCENT:.1f}% -> 0%\n"
            + f"Метод ДО: {r1['method_info']}\n"
            + f"Метод ПОСЛЕ: {r2['method_info']}\n"
            + f"Модель: {MODEL_PATH}\n"
            + f"Устройство: {self._device_display()} ({self.unet_device})\n"
        )
        self._write_results(report)
        self._show_result(single=False)
        context = "Вердикт по снимку ПОСЛЕ" + (" · после правки врача" if e2 else "")
        self._set_verdict(p2, context)
        self._show_notes(self.current_limitations, edit_note)

        vt1, _ = verdict_from_percent(p1)
        vt2, _ = verdict_from_percent(p2)
        self._set_metric(self.metric_before, "ДО", f"{p1:.2f}%",
                         "правка врача" if e1 else "помутнение", verdict_palette(vt1)[0])
        self._set_metric(self.metric_after, "ПОСЛЕ", f"{p2:.2f}%",
                         "правка врача" if e2 else "помутнение", verdict_palette(vt2)[0])
        self._set_metric(self.metric_change, "ИЗМЕНЕНИЕ", change_short, change_sub, change_color)

    def run_single(self):
        self.before_result = self._build_result("before")
        self._render_single()

    def run_compare(self):
        self.before_result = self._build_result("before")
        self.after_result = self._build_result("after")
        self._render_compare()

if __name__ == "__main__":
    root = tk.Tk()
    app = EyeComparisonApp(root)
    root.mainloop()

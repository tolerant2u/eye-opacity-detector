# -*- coding: utf-8 -*-
"""Фильтр входных снимков: «это глаз?» + «снимок различим?».

Две лёгкие модели:
1) YuNet (ONNX, OpenCV) — детектор лиц: фото лица не является целевым снимком;
2) MobileNetV2 (PyTorch, CPU) — бинарный классификатор «передний отрезок глаза / не глаз».

Плюс прозрачные проверки качества (яркость, пересвет, контраст, резкость).
Всё выполняется локально.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

GATE_INPUT = 224
EYE_CLASS_INDEX = 1  # 0 = не глаз, 1 = глаз (передний отрезок)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_EYE_THRESHOLD = 0.5
# 0.85: на 633 реальных снимках глаз YuNet с этим порогом не дал ложных срабатываний,
# а публичные фото лиц (Lena, Messi) уверенно детектируются (0.91).
DEFAULT_FACE_SCORE = 0.85
DEFAULT_FACE_MAX_SIDE = 1024
DEFAULT_QUALITY_MAX_SIDE = 512

# Пороги качества (подобраны по распределению 633 реальных снимков глаз;
# жёсткие пороги ловят только крайние случаи, чтобы не блокировать сложные глаза).
Q_HARD_DARK_MEAN = 10.0
Q_HARD_BRIGHT_MEAN = 240.0
Q_HARD_BRIGHT_FRAC = 0.75
Q_HARD_CONTRAST = 25.0
Q_HARD_SHARPNESS = 3.5

Q_LIMIT_DARK_MEAN = 35.0
Q_LIMIT_BRIGHT_MEAN = 185.0
Q_LIMIT_BRIGHT_FRAC = 0.30
Q_LIMIT_CONTRAST = 60.0
Q_LIMIT_SHARPNESS = 18.0


def make_gate_model():
    """MobileNetV2 с бинарной головой (0 — не глаз, 1 — глаз)."""
    model = mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    return model


def _normalize_tensor(batch_rgb_u8: np.ndarray) -> torch.Tensor:
    """uint8 RGB [B, H, W, 3] -> нормализованный float tensor [B, 3, H, W]."""
    x = batch_rgb_u8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


class EyeGate:
    def __init__(self, mobilenet_path, yunet_path=None, meta_path=None,
                 device="cpu", threshold=None, face_score=DEFAULT_FACE_SCORE):
        self.mobilenet_path = str(mobilenet_path)
        self.yunet_path = str(yunet_path) if yunet_path else None
        self.device = torch.device(device)
        self.face_score = float(face_score)
        self.threshold = float(threshold) if threshold is not None else DEFAULT_EYE_THRESHOLD
        self.meta = {}
        if meta_path and Path(meta_path).exists():
            try:
                self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
                if threshold is None and "eye_threshold" in self.meta:
                    self.threshold = float(self.meta["eye_threshold"])
            except Exception:
                self.meta = {}
        self.model = None
        if self.mobilenet_path and Path(self.mobilenet_path).exists():
            self.model = make_gate_model()
            state = torch.load(self.mobilenet_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            self.model.to(self.device)
            self.model.eval()
        self.face_detector = None
        if self.yunet_path and Path(self.yunet_path).exists():
            try:
                self.face_detector = cv2.FaceDetectorYN.create(
                    self.yunet_path, "", (320, 320), 0.6, 0.3, 5000)
            except Exception:
                self.face_detector = None

    # ---------- детектор лиц YuNet ----------
    def detect_face(self, bgr: np.ndarray) -> bool:
        if self.face_detector is None:
            return False
        h, w = bgr.shape[:2]
        scale = min(1.0, DEFAULT_FACE_MAX_SIDE / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        hh, ww = small.shape[:2]
        try:
            self.face_detector.setInputSize((ww, hh))
            ok, faces = self.face_detector.detect(small)
        except Exception:
            return False
        if not ok or faces is None:
            return False
        for f in faces:
            if len(f) >= 15 and float(f[-1]) >= self.face_score:
                return True
        return False

    # ---------- классификатор «глаз / не глаз» ----------
    def eye_probability(self, bgr: np.ndarray) -> float:
        if self.model is None:
            return 1.0  # фильтр недоступен — не блокируем работу
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (GATE_INPUT, GATE_INPUT), interpolation=cv2.INTER_AREA)
        x = _normalize_tensor(rgb[None, ...]).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
            return float(probs[EYE_CLASS_INDEX].detach().cpu().item())

    @staticmethod
    def image_quality(bgr: np.ndarray) -> dict:
        h, w = bgr.shape[:2]
        scale = min(1.0, DEFAULT_QUALITY_MAX_SIDE / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean = float(g.mean())
        dark_frac = float((g < 20).mean())
        bright_frac = float((g > 240).mean())
        p5, p95 = np.percentile(g, [5, 95])
        contrast = float(p95 - p5)
        sharpness = float(cv2.Laplacian(g, cv2.CV_32F).var())
        return {
            "mean_brightness": round(mean, 2),
            "dark_frac": round(dark_frac, 4),
            "bright_frac": round(bright_frac, 4),
            "contrast": round(contrast, 2),
            "sharpness": round(sharpness, 2),
        }

    # ---------- итоговая проверка ----------
    def evaluate(self, bgr: np.ndarray) -> dict:
        """Вернуть dict со статусом: ok / limited / rejected.

        Порядок проверок:
        1) лицо (YuNet) -> отказ;
        2) крайне плохое качество (темнота/пересвет/размытие/нет контраста) -> отказ;
        3) MobileNetV2: не глаз -> отказ;
        4) сниженное качество -> limited (анализ можно продолжить с пометкой);
        5) иначе ok.
        """
        quality = self.image_quality(bgr)

        def result(status, code, title, message, reasons, short, face=False, p_eye=None):
            return {
                "status": status, "code": code, "title": title, "message": message,
                "reasons": reasons, "short": short, "face": bool(face),
                "p_eye": None if p_eye is None else round(float(p_eye), 4),
                "threshold": round(float(self.threshold), 4),
                "quality": quality,
            }

        face = self.detect_face(bgr)
        if face:
            return result(
                "rejected", "face", "На снимке обнаружено лицо",
                "Это не снимок переднего отрезка глаза. Загрузите корректный снимок глаза (роговицы).",
                ["обнаружено лицо"], "обнаружено лицо", face=True, p_eye=0.0)

        hard = []
        limit = []
        if quality["mean_brightness"] < Q_HARD_DARK_MEAN:
            hard.append("слишком тёмный снимок")
        elif quality["mean_brightness"] < Q_LIMIT_DARK_MEAN:
            limit.append("низкая яркость")
        if (quality["mean_brightness"] > Q_HARD_BRIGHT_MEAN or
                quality["bright_frac"] > Q_HARD_BRIGHT_FRAC):
            hard.append("пересвеченный снимок")
        elif (quality["mean_brightness"] > Q_LIMIT_BRIGHT_MEAN or
              quality["bright_frac"] > Q_LIMIT_BRIGHT_FRAC):
            limit.append("пересвет")
        if quality["contrast"] < Q_HARD_CONTRAST:
            hard.append("нет различимого изображения (низкий контраст)")
        elif quality["contrast"] < Q_LIMIT_CONTRAST:
            limit.append("низкий контраст")
        if quality["sharpness"] < Q_HARD_SHARPNESS:
            hard.append("сильное размытие / невозможно различить")
        elif quality["sharpness"] < Q_LIMIT_SHARPNESS:
            limit.append("низкая резкость")

        if hard:
            reasons_txt = ", ".join(hard)
            return result(
                "rejected", "bad_quality", "Снимок невозможно различить",
                f"Причина: {reasons_txt}. Сделайте новый снимок при достаточном освещении и наводке на резкость.",
                hard, reasons_txt)

        p_eye = self.eye_probability(bgr) if self.model is not None else 1.0
        if self.model is not None and p_eye < self.threshold:
            return result(
                "rejected", "not_eye", "Снимок не распознан как фотография глаза",
                "Не удалось уверенно определить глаз / передний отрезок. Загрузите другой снимок.",
                ["не определяется глаз"], "не определяется глаз", p_eye=p_eye)

        if limit:
            reasons_txt = ", ".join(limit)
            return result(
                "limited", "low_quality", "Качество снимка снижено",
                f"Причина: {reasons_txt}. Оценка может быть ограничена.",
                limit, reasons_txt, p_eye=p_eye)

        return result(
            "ok", "ok", "Снимок пригоден",
            "Обведите роговицу на снимке и нажмите «Анализировать».",
            [], "", p_eye=p_eye)

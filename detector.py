"""
detector.py — Wrapper de Ultralytics YOLO para detección de EPP.

Estrategia de dos pasadas para no perder objetos pequeños:
  1. Inferencia de cuadro completo en alta resolución (imgsz 960/1280).
  2. (Opcional) Inferencia sobre el recorte ampliado (ROI) de cada `persona`
     a resolución propia: manos, guantes, gafas y herramientas ocupan muchos
     más píxeles dentro del recorte, lo que sube el recall en objetos pequeños.
Las detecciones de ambas pasadas se reproyectan a coordenadas del frame y se
fusionan con NMS por clase.

El seguimiento (track_id) NO se hace aquí: lo hace tracker_manager.py solo
sobre las personas, para que objetos pequeños con detección intermitente no
sean descartados por el tracker.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

import config as C

log = logging.getLogger(__name__)


@dataclass
class Detection:
    """Una detección en coordenadas del frame original."""
    cls_name: str
    conf: float
    xyxy: np.ndarray                     # float32 [x1, y1, x2, y2]
    track_id: int | None = None
    source: str = field(default="full")  # "full" | "roi"

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


# ---------------------------------------------------------------------------
# Utilidades geométricas
# ---------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre dos conjuntos de cajas xyxy (N,4) x (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def nms_per_class(dets: list[Detection], iou_thr: float) -> list[Detection]:
    """NMS independiente por clase (fusiona pasadas full + ROI)."""
    kept: list[Detection] = []
    by_cls: dict[str, list[Detection]] = {}
    for d in dets:
        by_cls.setdefault(d.cls_name, []).append(d)
    for group in by_cls.values():
        group.sort(key=lambda d: d.conf, reverse=True)
        boxes = np.stack([d.xyxy for d in group])
        suppressed = np.zeros(len(group), dtype=bool)
        ious = iou_matrix(boxes, boxes)
        for i in range(len(group)):
            if suppressed[i]:
                continue
            kept.append(group[i])
            suppressed |= ious[i] > iou_thr
    return kept


def expand_box(xyxy: np.ndarray, margin: float, w: int, h: int) -> tuple[int, int, int, int]:
    """Expande una caja un `margin` relativo y la recorta al frame."""
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - bw * margin))
    y1 = int(max(0, y1 - bh * margin * 0.5))
    x2 = int(min(w, x2 + bw * margin))
    y2 = int(min(h, y2 + bh * margin * 0.5))
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class EPPDetector:
    """Carga el modelo YOLO de EPP y ejecuta la inferencia full-frame + ROI."""

    def __init__(self, model_path: str | Path | None = None, **overrides):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Instale ultralytics: pip install -r requirements.txt") from exc

        cfg = dict(C.DETECTOR)
        cfg.update(overrides)
        self.cfg = cfg
        self.model_path = Path(model_path or C.MODEL_PATH)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo entrenado: {self.model_path}\n"
                "Entrénelo con:  python train_eval.py --mode train\n"
                "o copie sus pesos .pt a esa ruta (o use --model <ruta>)."
            )

        self.device = cfg["device"] or self._auto_device()
        self.half = bool(cfg["half"]) and str(self.device).startswith("cuda")
        self.model = YOLO(str(self.model_path))

        # Mapear índices del modelo a los nombres canónicos de config.py
        model_names = {int(k): str(v) for k, v in self.model.names.items()}
        self.idx_to_name = {i: n for i, n in model_names.items() if n in C.CLASS_NAMES}
        missing = set(C.CLASS_NAMES) - set(self.idx_to_name.values())
        if missing:
            log.warning("El modelo no contiene las clases: %s (se ignorarán)", sorted(missing))
        extra = set(model_names.values()) - set(C.CLASS_NAMES)
        if extra:
            log.warning("Clases del modelo fuera de la matriz normativa ignoradas: %s", sorted(extra))
        self._class_filter = sorted(self.idx_to_name)
        self._frame_count = 0
        self._warmup()

    # ------------------------------------------------------------------
    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            return "cpu"

    def _warmup(self) -> None:
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        try:
            self._predict([dummy], self.cfg["imgsz"])
        except Exception as exc:  # pragma: no cover
            log.warning("Warm-up falló: %s", exc)

    def _predict(self, images: Sequence[np.ndarray], imgsz: int):
        kwargs = dict(imgsz=imgsz, conf=C.MODEL_BASE_CONF, iou=self.cfg["iou_nms"],
                      max_det=self.cfg["max_det"], classes=self._class_filter,
                      device=self.device, verbose=False)
        if self.half:  # FP16 solo en GPU
            kwargs["half"] = True
        return self.model.predict(list(images), **kwargs)

    def _parse(self, result, offset=(0, 0), skip_person=False, source="full") -> list[Detection]:
        out: list[Detection] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ox, oy = offset
        for b, cf, ci in zip(xyxy, confs, clss):
            name = self.idx_to_name.get(int(ci))
            if name is None or (skip_person and name == C.PERSON_CLASS):
                continue
            if cf < C.CONF_THRESHOLDS[name]:
                continue
            b = b.copy()
            b[[0, 2]] += ox
            b[[1, 3]] += oy
            out.append(Detection(name, float(cf), b, source=source))
        return out

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detecta todas las clases en un frame BGR. Devuelve detecciones fusionadas."""
        h, w = frame.shape[:2]
        self._frame_count += 1
        dets = self._parse(self._predict([frame], self.cfg["imgsz"])[0])

        run_roi = self.cfg["use_roi"] and (self._frame_count % max(1, self.cfg["roi_interval"]) == 0)
        if run_roi:
            persons = [d for d in dets if d.cls_name == C.PERSON_CLASS
                       and min(d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1]) >= self.cfg["roi_min_person_px"]]
            persons.sort(key=lambda d: d.area, reverse=True)
            persons = persons[: self.cfg["roi_max_persons"]]
            crops, offsets = [], []
            for p in persons:
                x1, y1, x2, y2 = expand_box(p.xyxy, self.cfg["roi_margin"], w, h)
                if x2 - x1 < 16 or y2 - y1 < 16:
                    continue
                crops.append(np.ascontiguousarray(frame[y1:y2, x1:x2]))
                offsets.append((x1, y1))
            if crops:
                results = self._predict(crops, self.cfg["roi_imgsz"])
                for res, off in zip(results, offsets):
                    # La persona del recorte es redundante: se conserva la del cuadro completo.
                    dets.extend(self._parse(res, off, skip_person=True, source="roi"))

        return nms_per_class(dets, self.cfg["iou_nms"])

"""
tracker_manager.py — Seguimiento multi-persona, asociación EPP↔trabajador y
máquina de estados con histéresis temporal por individuo (Fase 2).

Flujo por frame:
  1. Solo las detecciones `persona` pasan por ByteTrack/BoT-SORT -> track_id estable.
  2. Cada EPP / herramienta / mano_desnuda se asigna a UNA persona según su
     contención en la zona anatómica correspondiente (cabeza, manos, torso, piernas).
  3. Por cada track_id: filtro de presencia con histéresis por elemento,
     inferencia de la herramienta en mano (con retención ante oclusiones),
     evaluación normativa y máquina de estados:

         CONFORME ──(falta EPP)──> ADVERTENCIA ──(> 2.5 s)──> INFRACCION_CONFIRMADA
             ^                         │                              │
             └──(conforme >= 1 s)──────┴──────────────────────────────┘
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

import numpy as np

import config as C
import rules_engine as R
from detector import Detection, iou_matrix

log = logging.getLogger(__name__)

STATE_OK = "CONFORME"
STATE_WARN = "ADVERTENCIA"
STATE_BAD = "INFRACCION_CONFIRMADA"


# ---------------------------------------------------------------------------
# Asociación espacial por zonas anatómicas
# ---------------------------------------------------------------------------
def zone_box(person_xyxy: np.ndarray, zone: str) -> np.ndarray:
    x1, y1, x2, y2 = person_xyxy
    w, h = x2 - x1, y2 - y1
    fx0, fy0, fx1, fy1 = C.ANATOMICAL_ZONES[zone]
    return np.array([x1 + fx0 * w, y1 + fy0 * h, x1 + fx1 * w, y1 + fy1 * h], dtype=np.float32)


def containment(item: np.ndarray, region: np.ndarray) -> float:
    """Fracción del área del objeto que cae dentro de la región."""
    ix1, iy1 = max(item[0], region[0]), max(item[1], region[1])
    ix2, iy2 = min(item[2], region[2]), min(item[3], region[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (item[2] - item[0]) * (item[3] - item[1]))
    return float(inter / area)


def associate_items(persons: list[Detection], items: list[Detection]) -> list[list[Detection]]:
    """
    Asigna cada objeto a la persona con mayor puntaje:
        score = 0.7 * contención en la zona anatómica + 0.3 * contención en el bbox
                - penalización por distancia al centro de la zona (desempate)
    Devuelve una lista paralela a `persons` con los objetos de cada una.
    """
    assigned: list[list[Detection]] = [[] for _ in persons]
    if not persons:
        return assigned
    for it in items:
        zone = C.ZONE_OF_CLASS.get(it.cls_name)
        if zone is None:
            continue
        best_i, best_s = -1, C.ASSOCIATION_MIN_SCORE
        cx, cy = it.center
        for i, p in enumerate(persons):
            zb = zone_box(p.xyxy, zone)
            s_zone = containment(it.xyxy, zb)
            if s_zone <= 0.0:
                continue
            s_body = containment(it.xyxy, p.xyxy)
            zw, zh = zb[2] - zb[0], zb[3] - zb[1]
            dist = np.hypot((cx - (zb[0] + zb[2]) / 2) / max(zw, 1), (cy - (zb[1] + zb[3]) / 2) / max(zh, 1))
            score = 0.7 * s_zone + 0.3 * s_body - 0.05 * dist
            if score > best_s:
                best_i, best_s = i, score
        if best_i >= 0:
            assigned[best_i].append(it)
    return assigned


@dataclass
class FrameEvidence:
    """Resumen de lo detectado sobre UNA persona en UN frame."""
    present: set[str]
    bare_hand: bool
    tools: dict[str, float]  # herramienta -> confianza máxima


def summarize_items(items: Iterable[Detection]) -> FrameEvidence:
    present, tools, bare = set(), {}, False
    for it in items:
        if it.cls_name in C.EPP_CLASSES:
            present.add(it.cls_name)
        elif it.cls_name == C.BARE_HAND_CLASS:
            bare = True
        elif it.cls_name in C.TOOL_CLASSES:
            tools[it.cls_name] = max(tools.get(it.cls_name, 0.0), it.conf)
    return FrameEvidence(present, bare, tools)


def unobservable_epp(person_xyxy: np.ndarray, frame_h: int) -> set[str]:
    """Si la persona está cortada por abajo y se ve 'achatada', no se ven las piernas."""
    x1, y1, x2, y2 = person_xyxy
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if y2 >= frame_h - 4 and h / w < C.LEGS_MIN_ASPECT:
        return {"pantalon_jean"}
    return set()


# ---------------------------------------------------------------------------
# Filtros temporales
# ---------------------------------------------------------------------------
class TimedRatio:
    """Fracción de frames positivos en una ventana deslizante de tiempo."""

    def __init__(self, window_s: float):
        self.window_s = window_s
        self._buf: deque[tuple[float, bool]] = deque()

    def push(self, t: float, value: bool) -> float:
        self._buf.append((t, value))
        while self._buf and t - self._buf[0][0] > self.window_s:
            self._buf.popleft()
        return self.ratio

    @property
    def ratio(self) -> float:
        if not self._buf:
            return 0.0
        return sum(v for _, v in self._buf) / len(self._buf)


class HysteresisFlag:
    """Bandera booleana con umbrales de encendido/apagado distintos (anti-parpadeo)."""

    def __init__(self, window_s=C.PRESENCE_WINDOW_S, on=C.PRESENCE_ON_RATIO, off=C.PRESENCE_OFF_RATIO):
        self.ratio = TimedRatio(window_s)
        self.on, self.off = on, off
        self.state = False

    def update(self, t: float, observed: bool) -> bool:
        r = self.ratio.push(t, observed)
        if not self.state and r >= self.on:
            self.state = True
        elif self.state and r <= self.off:
            self.state = False
        return self.state


# ---------------------------------------------------------------------------
# Estado por trabajador
# ---------------------------------------------------------------------------
@dataclass
class IncidentEvent:
    track_id: int
    timestamp: datetime
    activity: str
    tool: str
    missing: tuple[str, ...]
    event_type: str
    bbox: np.ndarray

    @property
    def missing_text(self) -> str:
        return R.missing_to_text(self.missing)


@dataclass
class PersonTrack:
    track_id: int
    bbox: np.ndarray
    first_seen: float
    last_seen: float
    presence: dict[str, HysteresisFlag] = field(default_factory=dict)
    tool_ratio: dict[str, TimedRatio] = field(default_factory=dict)
    active_tool: str | None = None
    tool_last_seen: float = -1e9
    state: str = STATE_OK
    warn_since: float | None = None
    ok_since: float | None = None
    last_incident_t: float = -1e9
    confirmed_activity: str | None = None
    result: R.RuleResult | None = None
    items: list[Detection] = field(default_factory=list)
    evaluating: bool = True     # dentro del periodo de gracia inicial
    incidents: int = 0

    def __post_init__(self):
        for cls in list(C.EPP_CLASSES) + [C.BARE_HAND_CLASS]:
            self.presence[cls] = HysteresisFlag()
        for tool in C.TOOL_CLASSES:
            self.tool_ratio[tool] = TimedRatio(C.PRESENCE_WINDOW_S)

    @property
    def activity(self) -> str:
        return R.infer_activity(self.active_tool)

    @property
    def missing(self) -> tuple[str, ...]:
        return self.result.missing if self.result else ()


# ---------------------------------------------------------------------------
# Adaptador hacia los trackers de Ultralytics
# ---------------------------------------------------------------------------
class _TrackerInput:
    """Imita la interfaz de `Boxes` que esperan BYTETracker/BOTSORT."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

    @property
    def xywh(self) -> np.ndarray:
        b = self.xyxy.copy()
        b[:, 2] = self.xyxy[:, 2] - self.xyxy[:, 0]
        b[:, 3] = self.xyxy[:, 3] - self.xyxy[:, 1]
        b[:, 0] = self.xyxy[:, 0] + b[:, 2] / 2
        b[:, 1] = self.xyxy[:, 1] + b[:, 3] / 2
        return b

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _TrackerInput(self.xyxy[idx], self.conf[idx], self.cls[idx])


class SimpleIoUTracker:
    """Respaldo si no se pueden importar los trackers de Ultralytics."""

    def __init__(self, iou_thr=0.3, max_age=60):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks: dict[int, tuple[np.ndarray, int]] = {}
        self.next_id = 1

    def update(self, inp: _TrackerInput, img=None) -> np.ndarray:
        ids = list(self.tracks)
        prev = np.array([self.tracks[i][0] for i in ids]).reshape(-1, 4)
        ious = iou_matrix(inp.xyxy, prev)
        out, used = [], set()
        for d in np.argsort(-inp.conf):
            j = int(np.argmax(ious[d])) if len(ids) else -1
            if j >= 0 and ious[d, j] >= self.iou_thr and ids[j] not in used:
                tid = ids[j]
            else:
                tid, self.next_id = self.next_id, self.next_id + 1
            used.add(tid)
            self.tracks[tid] = (inp.xyxy[d], 0)
            out.append([*inp.xyxy[d], tid, inp.conf[d], 0, d])
        for tid in list(self.tracks):
            if tid not in used:
                box, age = self.tracks[tid]
                if age + 1 > self.max_age:
                    del self.tracks[tid]
                else:
                    self.tracks[tid] = (box, age + 1)
        return np.array(out, dtype=np.float32).reshape(-1, 8)


def build_tracker(kind: str = C.TRACKER["type"], frame_rate: int = C.TRACKER["frame_rate"]):
    """Crea BYTETracker o BOTSORT de Ultralytics con los overrides de config.py."""
    try:
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.bot_sort import BOTSORT
        try:
            from ultralytics.utils import YAML  # ultralytics >= 8.3.1xx
            load = YAML.load
        except ImportError:  # versiones anteriores
            from ultralytics.utils import yaml_load as load

        cfg = load(check_yaml(f"{kind}.yaml"))
        cfg.update(C.TRACKER["overrides"])
        if kind == "botsort":
            cfg["with_reid"] = False
        cfg.setdefault("frame_rate", frame_rate)
        args = IterableSimpleNamespace(**cfg)
        cls = BOTSORT if kind == "botsort" else BYTETracker
        log.info("Tracker %s de Ultralytics inicializado", kind)
        try:
            return cls(args=args, frame_rate=frame_rate)   # ultralytics <= 8.3.x
        except TypeError:
            return cls(args)                               # versiones recientes (solo args)
    except Exception as exc:  # pragma: no cover
        log.warning("No se pudo crear el tracker de Ultralytics (%s). Uso IoU simple.", exc)
        return SimpleIoUTracker(max_age=C.TRACKER["overrides"]["track_buffer"])


# ---------------------------------------------------------------------------
# Gestor principal
# ---------------------------------------------------------------------------
class TrackerManager:
    def __init__(self, tracker=None):
        self.tracker = tracker or build_tracker()
        self.tracks: dict[int, PersonTrack] = {}

    def reset(self) -> None:
        self.tracker = build_tracker()
        self.tracks.clear()

    # ------------------------------------------------------------------
    def _track_persons(self, persons: list[Detection], frame: np.ndarray) -> list[Detection]:
        if not persons:
            inp = _TrackerInput(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
        else:
            inp = _TrackerInput(np.stack([p.xyxy for p in persons]),
                                np.array([p.conf for p in persons]),
                                np.zeros(len(persons)))
        out = np.asarray(self.tracker.update(inp, frame), dtype=np.float32)
        if out.size == 0:
            return []
        # Columnas Ultralytics: x1, y1, x2, y2, track_id, score, cls, idx_detección
        tracked = []
        for row in out.reshape(-1, out.shape[-1]):
            idx = int(row[-1])
            conf = persons[idx].conf if 0 <= idx < len(persons) else float(row[5])
            tracked.append(Detection(C.PERSON_CLASS, conf, row[:4].astype(np.float32), track_id=int(row[4])))
        return tracked

    # ------------------------------------------------------------------
    def update(self, detections: list[Detection], frame: np.ndarray, now: float
               ) -> tuple[list[PersonTrack], list[IncidentEvent]]:
        persons = [d for d in detections if d.cls_name == C.PERSON_CLASS]
        items = [d for d in detections if d.cls_name != C.PERSON_CLASS]
        tracked = self._track_persons(persons, frame)
        assigned = associate_items(tracked, items)
        frame_h = frame.shape[0]

        visible, events = [], []
        for det, its in zip(tracked, assigned):
            tid = det.track_id
            pt = self.tracks.get(tid)
            if pt is None:
                pt = PersonTrack(tid, det.xyxy, first_seen=now, last_seen=now)
                self.tracks[tid] = pt
            pt.bbox, pt.last_seen, pt.items = det.xyxy, now, its

            ev = summarize_items(its)
            present = {c for c in C.EPP_CLASSES if pt.presence[c].update(now, c in ev.present)}
            bare = pt.presence[C.BARE_HAND_CLASS].update(now, ev.bare_hand)
            self._update_tool(pt, ev, now)

            pt.result = R.evaluate(pt.activity, present, bare, unobservable_epp(det.xyxy, frame_h))
            pt.evaluating = (now - pt.first_seen) < C.PHASE2_NEW_TRACK_GRACE_S
            if not pt.evaluating:
                event = self._step_state(pt, now)
                if event:
                    events.append(event)
            visible.append(pt)

        for tid in [t for t, p in self.tracks.items() if now - p.last_seen > C.PHASE2_TRACK_LOST_S]:
            del self.tracks[tid]
        return visible, events

    # ------------------------------------------------------------------
    @staticmethod
    def _update_tool(pt: PersonTrack, ev: FrameEvidence, now: float) -> None:
        ratios = {t: pt.tool_ratio[t].push(now, t in ev.tools) for t in C.TOOL_CLASSES}
        best = max(ratios, key=ratios.get)
        if ratios[best] >= C.TOOL_ON_RATIO:
            pt.active_tool = best
            pt.tool_last_seen = now
        elif pt.active_tool is not None:
            if ratios[pt.active_tool] > 0:
                pt.tool_last_seen = now
            # Histéresis: se mantiene la actividad aunque la herramienta se ocluya un momento.
            if now - pt.tool_last_seen > C.TOOL_HOLD_S:
                pt.active_tool = None

    @staticmethod
    def _make_event(pt: PersonTrack, now: float) -> IncidentEvent:
        pt.last_incident_t = now
        pt.confirmed_activity = pt.activity
        pt.incidents += 1
        return IncidentEvent(
            track_id=pt.track_id,
            timestamp=datetime.now(),
            activity=pt.activity,
            tool=C.DISPLAY_NAMES[pt.active_tool] if pt.active_tool else "Ninguna",
            missing=pt.missing,
            event_type=R.event_type_for(pt.activity),
            bbox=pt.bbox.copy(),
        )

    def _step_state(self, pt: PersonTrack, now: float) -> IncidentEvent | None:
        assert pt.result is not None
        if pt.result.compliant:
            pt.warn_since = None
            if pt.state != STATE_OK:
                pt.ok_since = pt.ok_since if pt.ok_since is not None else now
                if now - pt.ok_since >= C.PHASE2_RECOVERY_S:
                    pt.state, pt.ok_since, pt.confirmed_activity = STATE_OK, None, None
            return None

        pt.ok_since = None
        if pt.state == STATE_OK:
            pt.state, pt.warn_since = STATE_WARN, now
            return None
        if pt.state == STATE_WARN:
            if pt.warn_since is None:
                pt.warn_since = now
            if now - pt.warn_since > C.PHASE2_CONFIRM_S:
                pt.state = STATE_BAD
                return self._make_event(pt, now)
            return None
        # STATE_BAD
        if pt.activity != pt.confirmed_activity:
            # Cambió la herramienta (p. ej. Base -> Corte): reconfirmar con las nuevas reglas.
            pt.state, pt.warn_since = STATE_WARN, now
            return None
        if now - pt.last_incident_t >= C.PHASE2_INCIDENT_REPEAT_S:
            return self._make_event(pt, now)
        return None

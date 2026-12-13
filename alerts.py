"""
alerts.py — Alertas sonoras/de voz (hilo independiente) y HUD visual (OpenCV).

* VoiceAlerter: cola + hilo daemon. La síntesis de voz (pyttsx3) y los pitidos
  nunca se ejecutan en el hilo de video, así no se pierden FPS. Incluye
  cooldown por mensaje para no saturar el audio.
* HUD: dibuja recuadros por persona, estado de la máquina de estados, EPP
  faltante, barra de progreso de Fase 1 y borde rojo intermitente ante
  infracciones confirmadas.
"""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
import unicodedata

import cv2
import numpy as np

import config as C

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
class VoiceAlerter:
    def __init__(self, enabled: bool = C.AUDIO["enabled"], cooldown_s: float = C.AUDIO["cooldown_s"]):
        self.enabled = enabled
        self.cooldown_s = cooldown_s
        self._last: dict[str, float] = {}
        self._q: queue.Queue = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, name="VoiceAlerter", daemon=True)
        self._thread.start()

    # API pública (no bloqueante) ----------------------------------------
    def say(self, text: str, key: str | None = None, beep: bool = False, force: bool = False) -> bool:
        """Encola un mensaje. Devuelve False si se descartó por cooldown o audio apagado."""
        if not self.enabled:
            return False
        key = key or text
        now = time.monotonic()
        if not force and now - self._last.get(key, -1e9) < self.cooldown_s:
            return False
        self._last[key] = now
        item = (text, beep)
        try:
            self._q.put_nowait(item)
        except queue.Full:  # descartar el más antiguo: prima la alerta más reciente
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put_nowait(item)
        return True

    def shutdown(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass

    # Hilo de audio --------------------------------------------------------
    def _worker(self) -> None:
        engine = None
        if sys.platform == "win32":  # SAPI5 requiere COM inicializado en este hilo
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                try:
                    import comtypes
                    comtypes.CoInitialize()
                except Exception:
                    pass
        while not self._stop.is_set():
            item = self._q.get()
            if item is None:
                break
            text, beep = item
            if beep:
                self._beep()
            try:
                if engine is None:
                    engine = self._init_engine()
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                log.warning("TTS no disponible (%s); se usa pitido.", exc)
                engine = None
                self._beep()

    @staticmethod
    def _init_engine():
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", C.AUDIO["rate"])
        engine.setProperty("volume", C.AUDIO["volume"])
        for v in engine.getProperty("voices"):
            ident = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
            if any(h in ident for h in C.AUDIO["voice_hint"]):
                engine.setProperty("voice", v.id)
                break
        return engine

    @staticmethod
    def _beep() -> None:
        try:
            if sys.platform == "win32":
                import winsound
                for _ in range(2):
                    winsound.Beep(1800, 180)
                return
            import pygame  # tono sintético multiplataforma
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1)
            t = np.linspace(0, 0.25, int(22050 * 0.25), False)
            tone = (np.sin(2 * np.pi * 1800 * t) * 16000).astype(np.int16)
            pygame.sndarray.make_sound(tone).play()
            time.sleep(0.3)
        except Exception:
            print("\a", end="", flush=True)


# ---------------------------------------------------------------------------
# HUD visual
# ---------------------------------------------------------------------------
def ascii_safe(text: str) -> str:
    """cv2.putText no dibuja tildes ni ñ: se normaliza a ASCII."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


STATE_COLORS = {
    "CONFORME": C.COLOR_OK,
    "ADVERTENCIA": C.COLOR_WARN,
    "INFRACCION_CONFIRMADA": C.COLOR_BAD,
}
ITEM_COLORS = {
    "camisa_trabajo": (200, 160, 60), "pantalon_jean": (160, 100, 40),
    "guantes_corte": (60, 220, 220), "gafas_seguridad": (220, 220, 60),
    "guantes_soldadura": (60, 160, 255), "mascara_soldadura": (255, 120, 200),
    "mano_desnuda": (40, 40, 235), "herramienta_corte": (255, 255, 255),
    "herramienta_soldadura": (180, 255, 180),
}


def _label(img, text, org, color, scale=0.55, thick=1):
    text = ascii_safe(text)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(max(th + 4, org[1]))
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 6, y + base), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0) if lum > 140 else (255, 255, 255), thick, cv2.LINE_AA)


def draw_item(img, det) -> None:
    color = ITEM_COLORS.get(det.cls_name, C.COLOR_INFO)
    x1, y1, x2, y2 = map(int, det.xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    _label(img, f"{det.cls_name} {det.conf:.2f}", (x1, y1 - 2), color, 0.4)


def draw_phase2(img: np.ndarray, tracks, fps: float = 0.0) -> np.ndarray:
    """HUD de vigilancia multi-persona."""
    any_bad = False
    for pt in tracks:
        for it in pt.items:
            draw_item(img, it)
        color = C.COLOR_INFO if pt.evaluating else STATE_COLORS.get(pt.state, C.COLOR_INFO)
        x1, y1, x2, y2 = map(int, pt.bbox)
        thick = 4 if pt.state == "INFRACCION_CONFIRMADA" else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        tool = C.DISPLAY_NAMES[pt.active_tool] if pt.active_tool else "sin herramienta"
        _label(img, f"ID {pt.track_id} | {pt.activity} ({tool})", (x1, y1 - 4), color)
        state_txt = "EVALUANDO" if pt.evaluating else pt.state
        _label(img, state_txt, (x1, y2 + 18), color, 0.5)
        if pt.missing and not pt.evaluating:
            for k, m in enumerate(pt.missing):
                _label(img, f"FALTA: {C.DISPLAY_NAMES[m]}", (x1, y2 + 40 + 20 * k), color, 0.5)
        if pt.state == "INFRACCION_CONFIRMADA":
            any_bad = True

    if any_bad and int(time.time() * 3) % 2 == 0:  # borde rojo intermitente
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), C.COLOR_BAD, 12)
    _label(img, f"FASE 2 | Personas: {len(tracks)} | {fps:4.1f} FPS", (8, 24), (40, 40, 40))
    return img


def draw_phase1(img: np.ndarray, person, items, status, fps: float = 0.0) -> np.ndarray:
    """HUD de verificación pre-ingreso (una persona)."""
    from rules_engine import P1_APTO, P1_NO_APTO, P1_EVALUATING
    for it in items:
        draw_item(img, it)
    if status.state == P1_APTO:
        color, banner = C.COLOR_OK, "APTO PARA TRABAJAR"
    elif status.state == P1_NO_APTO or (status.state == P1_EVALUATING and status.missing):
        color, banner = C.COLOR_BAD, "NO APTO"
    elif status.state == P1_EVALUATING:
        color, banner = C.COLOR_WARN, "VERIFICANDO..."
    else:
        color, banner = C.COLOR_INFO, "EN ESPERA"
    if person is not None:
        x1, y1, x2, y2 = map(int, person.xyxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    h, w = img.shape[:2]
    _label(img, banner, (10, 40), color, 1.0, 2)
    if status.state == P1_EVALUATING:
        bw = int((w - 20) * status.progress)
        cv2.rectangle(img, (10, h - 30), (w - 10, h - 12), (60, 60, 60), -1)
        cv2.rectangle(img, (10, h - 30), (10 + bw, h - 12), C.COLOR_OK, -1)
    for k, m in enumerate(status.missing):
        _label(img, f"FALTA: {C.DISPLAY_NAMES.get(m, m)}", (10, 75 + 24 * k), C.COLOR_BAD, 0.6)
    _label(img, f"FASE 1 | {fps:4.1f} FPS", (w - 170, 24), (40, 40, 40))
    return img

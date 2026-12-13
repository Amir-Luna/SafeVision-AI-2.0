"""
rules_engine.py — Motor de evaluación normativa.

* Fase 1: el trabajador ELIGE la actividad (Corte / Soldadura) y se valida
  durante una ventana temporal (Phase1Validator).
* Fase 2: la actividad se INFIERE de la herramienta portada en mano
  (sin herramienta => Base) y se evalúa frame a frame (evaluate()).

Este módulo no depende de YOLO ni de OpenCV: es lógica pura y testeable.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import config as C


# ---------------------------------------------------------------------------
# Evaluación instantánea
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RuleResult:
    activity: str
    required: tuple[str, ...]
    present: tuple[str, ...]
    missing: tuple[str, ...]
    unobservable: tuple[str, ...] = ()

    @property
    def compliant(self) -> bool:
        return not self.missing

    @property
    def missing_text(self) -> str:
        return missing_to_text(self.missing)


def required_epp(activity: str) -> tuple[str, ...]:
    """EPP exigido por la matriz normativa para una actividad."""
    try:
        return C.EPP_RULES[activity]
    except KeyError as exc:
        raise ValueError(f"Actividad no permitida en el laboratorio: {activity!r}") from exc


def infer_activity(tool: str | None) -> str:
    """Fase 2: herramienta en mano -> actividad. Sin herramienta -> Base."""
    if tool is None:
        return C.ACT_BASE
    return C.TOOL_TO_ACTIVITY.get(tool, C.ACT_BASE)


def event_type_for(activity: str) -> str:
    return C.EVENT_BASE if activity == C.ACT_BASE else C.EVENT_TOOL_ACTIVE


def missing_to_text(missing: Iterable[str]) -> str:
    return ", ".join(C.DISPLAY_NAMES.get(m, m) for m in missing)


def evaluate(activity: str,
             present: Iterable[str],
             bare_hand: bool = False,
             unobservable: Iterable[str] = ()) -> RuleResult:
    """
    Evalúa el cumplimiento de un trabajador.

    present      : clases de EPP detectadas (ya filtradas temporalmente si aplica).
    bare_hand    : se detectó `mano_desnuda`. Si la actividad exige guantes,
                   una mano desnuda invalida el guante aunque el otro esté puesto.
    unobservable : EPP que no puede verificarse (p. ej. piernas fuera de cuadro);
                   no se reporta como faltante, pero tampoco como presente.
    """
    req = required_epp(activity)
    present_set = set(present)
    unobs = set(unobservable)
    missing = [r for r in req if r not in present_set and r not in unobs]
    if bare_hand:
        for r in req:
            if r in C.GLOVE_CLASSES and r not in missing:
                missing.append(r)
    order = {name: i for i, name in enumerate(req)}
    missing.sort(key=lambda m: order.get(m, 99))
    return RuleResult(
        activity=activity,
        required=req,
        present=tuple(r for r in req if r in present_set),
        missing=tuple(missing),
        unobservable=tuple(r for r in req if r in unobs),
    )


# ---------------------------------------------------------------------------
# Fase 1 — validación temporal pre-ingreso
# ---------------------------------------------------------------------------
P1_IDLE = "INACTIVO"
P1_EVALUATING = "EVALUANDO"
P1_APTO = "APTO"
P1_NO_APTO = "NO APTO"


@dataclass
class Phase1Status:
    state: str = P1_IDLE
    progress: float = 0.0               # 0..1 de la ventana de validación
    ok_ratio: float = 0.0               # fracción de frames conformes en la ventana
    missing: tuple[str, ...] = ()       # lo que falta AHORA (o el motivo final)
    message: str = ""
    person_visible: bool = False
    attempt_failed: bool = False        # True solo en el frame en que se reinicia el conteo
    final: bool = False
    session: int = 0

    @property
    def missing_text(self) -> str:
        return missing_to_text(self.missing)


@dataclass
class Phase1Validator:
    """
    Aprueba solo si, durante PHASE1_WINDOW_S, el trabajador mantiene el 100 % del
    EPP requerido en >= PHASE1_MIN_OK_RATIO de los frames.

    * Si la fracción de frames fallidos supera el 20 % (ya es imposible llegar
      al 80 %), el conteo se reinicia y se informa qué falta.
    * Si la persona sale de cuadro más de PHASE1_ABSENCE_RESET_S, se reinicia.
    * Si no aprueba antes de PHASE1_TIMEOUT_S => NO APTO definitivo.
    """
    window_s: float = C.PHASE1_WINDOW_S
    min_ok_ratio: float = C.PHASE1_MIN_OK_RATIO
    min_frames: int = C.PHASE1_MIN_FRAMES
    absence_reset_s: float = C.PHASE1_ABSENCE_RESET_S
    timeout_s: float = C.PHASE1_TIMEOUT_S

    activity: str | None = None
    status: Phase1Status = field(default_factory=Phase1Status)
    _session: int = 0
    _t_start: float = 0.0
    _window_start: float | None = None
    _frames: list[bool] = field(default_factory=list)
    _miss_counter: Counter = field(default_factory=Counter)
    _absent_since: float | None = None
    _last_missing: tuple[str, ...] = ()

    # ------------------------------------------------------------------
    def start(self, activity: str, now: float) -> None:
        if activity not in C.PHASE1_ACTIVITIES:
            raise ValueError(f"Fase 1 solo admite {C.PHASE1_ACTIVITIES}, no {activity!r}")
        self.activity = activity
        self._session += 1
        self._t_start = now
        self._reset_window()
        self._absent_since = None
        self._last_missing = ()
        self.status = Phase1Status(state=P1_EVALUATING, session=self._session,
                                   message="Colóquese frente a la cámara")

    def cancel(self) -> None:
        self.activity = None
        self.status = Phase1Status(state=P1_IDLE, session=self._session)

    @property
    def active(self) -> bool:
        return self.status.state == P1_EVALUATING

    def _reset_window(self) -> None:
        self._window_start = None
        self._frames = []
        self._miss_counter = Counter()

    def _finish(self, state: str, missing: tuple[str, ...], msg: str) -> Phase1Status:
        self.status = Phase1Status(state=state, progress=1.0 if state == P1_APTO else 0.0,
                                   ok_ratio=self.status.ok_ratio, missing=missing,
                                   message=msg, person_visible=self.status.person_visible,
                                   final=True, session=self._session)
        return self.status

    # ------------------------------------------------------------------
    def update(self, now: float, person_visible: bool, present: Iterable[str] = (),
               bare_hand: bool = False, unobservable: Iterable[str] = ()) -> Phase1Status:
        if not self.active:
            return self.status
        assert self.activity is not None

        # --- Tiempo máximo agotado: NO APTO definitivo ---
        if now - self._t_start > self.timeout_s:
            reason = self._last_missing or ((C.PERSON_CLASS,) if not person_visible else ())
            return self._finish(P1_NO_APTO, reason, "Tiempo de verificación agotado")

        # --- Persona fuera de cuadro ---
        if not person_visible:
            if self._absent_since is None:
                self._absent_since = now
            if now - self._absent_since >= self.absence_reset_s and self._frames:
                self._reset_window()
            self.status = Phase1Status(state=P1_EVALUATING, progress=0.0, missing=self._last_missing,
                                       message="Persona fuera de cuadro: el conteo se reinicia",
                                       person_visible=False, session=self._session)
            return self.status
        self._absent_since = None

        # --- Frame válido: evaluar la regla ---
        res = evaluate(self.activity, present, bare_hand, unobservable)
        if self._window_start is None:
            self._window_start = now
        self._frames.append(res.compliant)
        self._miss_counter.update(res.missing)
        n = len(self._frames)
        fails = n - sum(self._frames)
        ok_ratio = (n - fails) / n
        elapsed = now - self._window_start

        # Frames esperados en la ventana completa (según los FPS observados).
        est_fps = n / elapsed if elapsed > 0.2 else 0.0
        expected_n = max(n, self.min_frames, int(est_fps * self.window_s))
        allowed_fails = (1.0 - self.min_ok_ratio) * expected_n

        # Imposible alcanzar el 80 % => reiniciar indicando lo que falta.
        if fails > allowed_fails:
            frequent = tuple(m for m in required_epp(self.activity)
                             if self._miss_counter[m] >= max(1, fails // 2))
            self._last_missing = frequent or res.missing
            self._reset_window()
            self.status = Phase1Status(state=P1_EVALUATING, progress=0.0, ok_ratio=ok_ratio,
                                       missing=self._last_missing,
                                       message="NO APTO — falta: " + missing_to_text(self._last_missing),
                                       person_visible=True, attempt_failed=True, session=self._session)
            return self.status

        # Ventana completa con suficientes frames y >= 80 % conformes => APTO.
        if elapsed >= self.window_s and n >= self.min_frames and ok_ratio >= self.min_ok_ratio:
            self._last_missing = ()
            self.status.ok_ratio = ok_ratio
            self.status.person_visible = True
            return self._finish(P1_APTO, (), "APTO PARA TRABAJAR")

        if not res.compliant:
            self._last_missing = res.missing
        self.status = Phase1Status(
            state=P1_EVALUATING,
            progress=min(1.0, elapsed / self.window_s),
            ok_ratio=ok_ratio,
            missing=res.missing,
            message=("Mantenga la posición…" if res.compliant
                     else "Falta: " + res.missing_text),
            person_visible=True,
            session=self._session,
        )
        return self.status

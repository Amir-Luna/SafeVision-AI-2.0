"""
Pruebas de la lógica (sin modelo YOLO ni cámara): reglas, validador de Fase 1,
asociación por zonas y máquina de estados de Fase 2.

    python -m pytest tests -q        (o)       python tests/test_logic.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C  # noqa: E402
import rules_engine as R  # noqa: E402
from detector import Detection  # noqa: E402
from tracker_manager import (STATE_BAD, STATE_OK, STATE_WARN, SimpleIoUTracker,  # noqa: E402
                             TrackerManager, associate_items)

FULL_CORTE = {"guantes_corte", "gafas_seguridad", "camisa_trabajo", "pantalon_jean"}
FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def det(name, box, conf=0.9):
    return Detection(name, conf, np.array(box, dtype=np.float32))


# ---------------------------------------------------------------- reglas
def test_rules():
    assert R.evaluate("Corte", FULL_CORTE).compliant
    r = R.evaluate("Soldadura", {"camisa_trabajo", "pantalon_jean", "guantes_soldadura"})
    assert r.missing == ("mascara_soldadura",)
    # mano desnuda invalida el guante
    r = R.evaluate("Corte", FULL_CORTE, bare_hand=True)
    assert r.missing == ("guantes_corte",)
    # base no exige guantes
    assert R.evaluate("Base", {"camisa_trabajo", "pantalon_jean"}, bare_hand=True).compliant
    # piernas no observables no cuentan como faltante
    assert R.evaluate("Base", {"camisa_trabajo"}, unobservable={"pantalon_jean"}).compliant
    assert R.infer_activity("herramienta_soldadura") == "Soldadura"
    assert R.infer_activity(None) == "Base"


# ---------------------------------------------------------------- fase 1
def run_p1(seq, fps=15):
    v = R.Phase1Validator()
    v.start("Corte", 0.0)
    st, failed = None, 0
    for i, (vis, present) in enumerate(seq):
        st = v.update(i / fps, vis, present)
        failed += st.attempt_failed
        if st.final:
            break
    return st, failed


def test_phase1_pass_with_flicker():
    # 10 % de frames con un guante perdido (parpadeo) -> APTO
    seq = [(True, FULL_CORTE - ({"guantes_corte"} if i % 10 == 0 else set())) for i in range(80)]
    st, _ = run_p1(seq)
    assert st.state == R.P1_APTO and st.final


def test_phase1_missing_resets_and_times_out():
    seq = [(True, FULL_CORTE - {"gafas_seguridad"})] * (15 * 25)
    st, failed = run_p1(seq)
    assert failed > 0
    assert st.state == R.P1_NO_APTO and "gafas_seguridad" in st.missing


def test_phase1_out_of_frame_resets():
    seq = [(True, FULL_CORTE)] * 30 + [(False, set())] * 15 + [(True, FULL_CORTE)] * 60
    v = R.Phase1Validator()
    v.start("Corte", 0.0)
    approved_at = None
    for i, (vis, p) in enumerate(seq):
        st = v.update(i / 15, vis, p)
        if st.final:
            approved_at = i
            break
    # Debe aprobar ~3 s DESPUÉS de volver al cuadro (frame 45 + 45)
    assert approved_at is not None and approved_at >= 45 + 44


# ---------------------------------------------------------------- asociación
def test_association_two_people():
    p1, p2 = det("persona", [100, 100, 300, 700]), det("persona", [600, 100, 800, 700])
    items = [det("gafas_seguridad", [170, 120, 230, 150]),   # cabeza p1
             det("guantes_corte", [580, 400, 620, 450]),     # mano izquierda de p2
             det("pantalon_jean", [110, 450, 290, 700])]     # piernas p1
    a = associate_items([p1, p2], items)
    assert {d.cls_name for d in a[0]} == {"gafas_seguridad", "pantalon_jean"}
    assert {d.cls_name for d in a[1]} == {"guantes_corte"}


# ---------------------------------------------------------------- fase 2
def test_phase2_state_machine():
    tm = TrackerManager(SimpleIoUTracker())
    person = [100, 100, 300, 700]
    tool = det("herramienta_corte", [280, 380, 380, 440])
    full = [det("persona", person), tool,
            det("guantes_corte", [270, 390, 310, 430]), det("gafas_seguridad", [170, 120, 230, 150]),
            det("camisa_trabajo", [110, 180, 290, 450]), det("pantalon_jean", [110, 450, 290, 700])]
    no_glasses = [d for d in full if d.cls_name != "gafas_seguridad"]
    fps, t, events = 15, 0.0, []

    def run(dets, seconds):
        nonlocal t
        for _ in range(int(seconds * fps)):
            tracks, evs = tm.update(dets, FRAME, t)
            events.extend(evs)
            t += 1 / fps
        return tracks[0]

    pt = run(full, 2.0)
    assert pt.activity == "Corte" and pt.state == STATE_OK
    pt = run(no_glasses, 1.5)
    assert pt.state == STATE_WARN and not events
    pt = run(no_glasses, 2.0)            # > 2.5 s desde que faltan
    assert pt.state == STATE_BAD and len(events) == 1
    ev = events[0]
    assert ev.missing == ("gafas_seguridad",) and ev.event_type == C.EVENT_TOOL_ACTIVE
    pt = run(full, 2.0)                  # se vuelve a poner las gafas
    assert pt.state == STATE_OK


def test_phase2_base_without_tool():
    tm = TrackerManager(SimpleIoUTracker())
    dets = [det("persona", [100, 100, 300, 700]), det("camisa_trabajo", [110, 180, 290, 450])]
    evs = []
    for i in range(15 * 5):
        _, e = tm.update(dets, FRAME, i / 15)
        evs += e
    assert len(evs) == 1 and evs[0].activity == "Base" and evs[0].event_type == C.EVENT_BASE
    assert evs[0].missing == ("pantalon_jean",)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)

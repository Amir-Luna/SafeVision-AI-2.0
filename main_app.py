"""
main_app.py — Interfaz gráfica (CustomTkinter) del sistema de control de EPP.

Pestañas:
  * Fase 1 · Registro       : formulario + verificación temporal pre-ingreso.
  * Fase 2 · Vigilancia     : monitor multi-persona en tiempo real.
  * Historial               : consulta y exportación CSV de la base de datos.

Hilos:
  * Hilo GUI (Tk)           : solo dibuja y atiende eventos.
  * VisionWorker            : captura + YOLO + tracker + reglas + HUD.
  * VoiceAlerter            : síntesis de voz / pitidos.
  * IncidentRecorder        : evidencias JPG + inserción SQLite.
La comunicación es por colas (frames: tamaño 1, se descartan los viejos;
eventos: sin pérdida).

Uso:
    python main_app.py                          # webcam 0
    python main_app.py --source video.mp4       # video de prueba
    python main_app.py --model models/epp_yolo_best.pt --imgsz 1280 --tracker botsort
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import queue
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
from PIL import Image

import config as C
import rules_engine as R
from alerts import VoiceAlerter, draw_phase1, draw_phase2
from database import TABLES, EPPDatabase, IncidentRecorder
from tracker_manager import (TrackerManager, associate_items, build_tracker,
                             summarize_items, unobservable_epp)

log = logging.getLogger("epp")

FASE1, FASE2 = "fase1", "fase2"
TAB1, TAB2, TAB3 = "Fase 1 · Registro", "Fase 2 · Vigilancia", "Historial"


# ---------------------------------------------------------------------------
# Fuente de video
# ---------------------------------------------------------------------------
class VideoSource:
    """Webcam (índice) o archivo de video. Para archivos usa el tiempo del video."""

    def __init__(self, spec: str):
        spec = str(spec).strip()
        self.is_file = not spec.isdigit()
        if self.is_file:
            if not Path(spec).exists():
                raise RuntimeError(f"No existe el archivo de video: {spec}")
            self.cap = cv2.VideoCapture(spec)
        else:
            idx = int(spec)
            self.cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAMERA_RESOLUTION[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAMERA_RESOLUTION[1])
        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la fuente de video: {spec}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 < fps < 121 else 30.0
        self.frame_idx = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok and self.is_file:  # bucle del video de prueba
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        self.frame_idx += 1
        now = self.frame_idx / self.fps if self.is_file else time.monotonic()
        return ok, frame, now

    def release(self):
        self.cap.release()


# ---------------------------------------------------------------------------
# Hilo de visión
# ---------------------------------------------------------------------------
class VisionWorker(threading.Thread):
    def __init__(self, app: "EPPApp", source_spec: str, mode: str):
        super().__init__(daemon=True, name=f"VisionWorker-{mode}")
        self.app, self.spec, self.mode = app, source_spec, mode
        self.stop_event = threading.Event()
        self.tm = TrackerManager(build_tracker(app.tracker_kind)) if mode == FASE2 else None

    def stop(self):
        self.stop_event.set()

    def run(self):
        try:
            src = VideoSource(self.spec)
        except Exception as exc:
            self.app.events.put(("error", str(exc)))
            return
        fps, t_prev = 0.0, time.perf_counter()
        wall0, media0 = time.monotonic(), None
        try:
            while not self.stop_event.is_set():
                ok, frame, now = src.read()
                if not ok:
                    self.app.events.put(("error", "Se perdió la señal de video."))
                    break
                dets = self.app.detector.detect(frame)
                if self.mode == FASE2:
                    vis, info = self._phase2(frame, dets, now, fps)
                else:
                    vis, info = self._phase1(frame, dets, now, fps)
                self.app.put_frame(self.mode, vis, info)

                t = time.perf_counter()
                fps = 0.9 * fps + 0.1 * (1.0 / max(t - t_prev, 1e-6)) if fps else 1.0 / max(t - t_prev, 1e-6)
                t_prev = t
                if src.is_file:  # no reproducir más rápido que el tiempo real
                    media0 = now if media0 is None else media0
                    lag = (now - media0) - (time.monotonic() - wall0)
                    if lag > 0:
                        time.sleep(min(lag, 0.1))
        except Exception as exc:
            log.exception("Error en el hilo de visión")
            self.app.events.put(("error", f"Error de procesamiento: {exc}"))
        finally:
            src.release()

    # --- Fase 1 ----------------------------------------------------------
    def _phase1(self, frame, dets, now, fps):
        persons = [d for d in dets if d.cls_name == C.PERSON_CLASS]
        items = [d for d in dets if d.cls_name != C.PERSON_CLASS]
        main = max(persons, key=lambda d: d.area) if persons else None  # trabajador frente a cámara
        mine, present, bare, unobs = [], set(), False, set()
        if main is not None:
            mine = associate_items([main], items)[0]
            ev = summarize_items(mine)
            present, bare = ev.present, ev.bare_hand
            unobs = unobservable_epp(main.xyxy, frame.shape[0])

        app = self.app
        with app.p1_lock:
            if app.p1_start_request is not None:  # el inicio usa el reloj de este hilo
                app.validator.start(app.p1_start_request, now)
                app.p1_start_request = None
            status = app.validator.update(now, main is not None, present, bare, unobs)
            status = dataclasses.replace(status)
        if status.attempt_failed or status.final:
            app.events.put(("p1", status))
        vis = draw_phase1(frame, main, mine, status, fps)
        return vis, status

    # --- Fase 2 ----------------------------------------------------------
    def _phase2(self, frame, dets, now, fps):
        tracks, events = self.tm.update(dets, frame, now)
        vis = draw_phase2(frame, tracks, fps)
        for ev in events:
            self.app.recorder.record(ev, vis)
            self.app.voice.say(f"Alerta. Trabajador {ev.track_id}. Falta {ev.missing_text}",
                               key=f"f2:{ev.track_id}:{ev.missing}", beep=C.AUDIO["beep_on_incident"])
        summary = []
        for pt in sorted(tracks, key=lambda p: p.track_id):
            tool = C.DISPLAY_NAMES[pt.active_tool] if pt.active_tool else "sin herramienta"
            state = "EVALUANDO" if pt.evaluating else pt.state
            line = f"ID {pt.track_id:>3} | {pt.activity:<9} | {tool}\n      {state}"
            if pt.missing and not pt.evaluating:
                line += f"  — falta: {R.missing_to_text(pt.missing)}"
            summary.append((pt.state, line))
        return vis, summary


# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------
class EPPApp(ctk.CTk):
    def __init__(self, model_path: str | None, source: str, voice: bool = True,
                 detector_overrides: dict | None = None, tracker_kind: str = C.TRACKER["type"]):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("Control de EPP — Laboratorio de Mecanizado y Soldadura")
        self.geometry("1440x880")
        self.minsize(1150, 720)

        self.tracker_kind = tracker_kind
        self.db = EPPDatabase()
        self.voice = VoiceAlerter(enabled=voice)
        self.events: queue.Queue = queue.Queue()
        self.frames: queue.Queue = queue.Queue(maxsize=1)
        self.recorder = IncidentRecorder(self.db, on_saved=lambda i, e, p: self.events.put(("incident", i, e, p)))
        self.detector = None
        self.worker: VisionWorker | None = None

        self.validator = R.Phase1Validator()
        self.p1_lock = threading.Lock()
        self.p1_start_request: str | None = None
        self.p1_person: tuple[str, str, str] | None = None
        self._handled_session = 0
        self._p1_alert_last: dict[str, float] = {}
        self._incident_count = 0
        self._last_panel_update = 0.0
        self._imgs = {}

        self._build_ui(source)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        threading.Thread(target=self._load_model, args=(model_path, detector_overrides or {}),
                         daemon=True).start()
        self.after(20, self._poll)

    # ======================= Construcción de la UI ========================
    def _build_ui(self, source: str):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        head = ctk.CTkFrame(self, corner_radius=0)
        head.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(head, text="🦺 Control de EPP con YOLO", font=ctk.CTkFont(size=20, weight="bold")
                     ).pack(side="left", padx=14, pady=8)
        self.model_lbl = ctk.CTkLabel(head, text="Cargando modelo…", text_color="orange")
        self.model_lbl.pack(side="right", padx=14)
        self.voice_var = ctk.BooleanVar(value=self.voice.enabled)
        ctk.CTkSwitch(head, text="Voz", variable=self.voice_var,
                      command=lambda: setattr(self.voice, "enabled", self.voice_var.get())).pack(side="right", padx=8)
        ctk.CTkButton(head, text="Abrir video…", width=110, command=self._pick_video).pack(side="right", padx=4)
        self.source_var = ctk.StringVar(value=source)
        ctk.CTkEntry(head, textvariable=self.source_var, width=260).pack(side="right", padx=4)
        ctk.CTkLabel(head, text="Fuente (índice webcam o ruta):").pack(side="right", padx=4)

        self.tabs = ctk.CTkTabview(self, command=self._on_tab_change)
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=8, pady=(4, 8))
        for name in (TAB1, TAB2, TAB3):
            self.tabs.add(name)
        self._build_tab1(self.tabs.tab(TAB1))
        self._build_tab2(self.tabs.tab(TAB2))
        self._build_tab3(self.tabs.tab(TAB3))

    def _video_panel(self, parent, col: int) -> ctk.CTkLabel:
        frame = ctk.CTkFrame(parent, fg_color="#111111")
        frame.grid(row=0, column=col, sticky="nsew", padx=6, pady=6)
        frame.grid_propagate(False)
        lbl = ctk.CTkLabel(frame, text="Sin video", text_color="gray")
        lbl.place(relx=0.5, rely=0.5, anchor="center")
        lbl.container = frame
        return lbl

    def _build_tab1(self, tab):
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(0, weight=1)
        left = ctk.CTkFrame(tab, width=380)
        left.grid(row=0, column=0, sticky="ns", padx=6, pady=6)
        left.grid_propagate(False)
        f_big = ctk.CTkFont(size=30, weight="bold")

        ctk.CTkLabel(left, text="Registro de ingreso", font=ctk.CTkFont(size=18, weight="bold")).pack(pady=(14, 8))
        ctk.CTkLabel(left, text="Nombre completo").pack(anchor="w", padx=16)
        self.name_entry = ctk.CTkEntry(left, placeholder_text="Ej. Ana Pérez Rojas")
        self.name_entry.pack(fill="x", padx=16, pady=(0, 8))
        ctk.CTkLabel(left, text="Número de identificación").pack(anchor="w", padx=16)
        self.id_entry = ctk.CTkEntry(left, placeholder_text="Ej. 1234567 LP")
        self.id_entry.pack(fill="x", padx=16, pady=(0, 8))
        ctk.CTkLabel(left, text="Actividad").pack(anchor="w", padx=16)
        self.act_var = ctk.StringVar(value=C.ACT_CORTE)
        ctk.CTkSegmentedButton(left, values=list(C.PHASE1_ACTIVITIES), variable=self.act_var,
                               command=lambda _v: self._update_required_lbl()).pack(fill="x", padx=16)
        self.req_lbl = ctk.CTkLabel(left, text="", wraplength=340, justify="left", text_color="#9ecbff")
        self.req_lbl.pack(anchor="w", padx=16, pady=6)
        self._update_required_lbl()

        btns = ctk.CTkFrame(left, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=6)
        self.start_btn = ctk.CTkButton(btns, text="▶ Iniciar verificación", command=self._start_phase1,
                                       state="disabled")
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(btns, text="Cancelar", fg_color="gray30", width=90,
                      command=self._cancel_phase1).pack(side="left")

        self.p1_state_lbl = ctk.CTkLabel(left, text="EN ESPERA", font=f_big, text_color="gray70")
        self.p1_state_lbl.pack(pady=(18, 4))
        self.p1_progress = ctk.CTkProgressBar(left)
        self.p1_progress.set(0)
        self.p1_progress.pack(fill="x", padx=16)
        self.p1_msg_lbl = ctk.CTkLabel(left, text="", wraplength=340)
        self.p1_msg_lbl.pack(padx=16, pady=6)
        ctk.CTkLabel(left, text="Elementos faltantes:").pack(anchor="w", padx=16)
        self.p1_missing = ctk.CTkTextbox(left, height=130, font=ctk.CTkFont(size=15), text_color="#ff6b6b")
        self.p1_missing.pack(fill="x", padx=16, pady=(0, 10))
        self.p1_missing.configure(state="disabled")

        self.video1 = self._video_panel(tab, 1)

    def _build_tab2(self, tab):
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)
        self.video2 = self._video_panel(tab, 0)
        right = ctk.CTkFrame(tab, width=420)
        right.grid(row=0, column=1, sticky="ns", padx=6, pady=6)
        right.grid_propagate(False)

        btns = ctk.CTkFrame(right, fg_color="transparent")
        btns.pack(fill="x", padx=12, pady=10)
        self.start2_btn = ctk.CTkButton(btns, text="▶ Iniciar vigilancia", command=self._start_phase2,
                                        state="disabled")
        self.start2_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(btns, text="■ Detener", fg_color="gray30", width=100,
                      command=self._stop_worker).pack(side="left")

        self.p2_counts = ctk.CTkLabel(right, text="Personas: 0 | Infracciones activas: 0 | Incidentes: 0")
        self.p2_counts.pack(padx=12, anchor="w")
        ctk.CTkLabel(right, text="Trabajadores en cámara", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=12)
        self.p2_tracks = ctk.CTkTextbox(right, height=260, font=ctk.CTkFont(family="Consolas", size=12))
        self.p2_tracks.pack(fill="x", padx=12, pady=(0, 8))
        ctk.CTkLabel(right, text="Incidentes registrados", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=12)
        self.p2_incidents = ctk.CTkTextbox(right, font=ctk.CTkFont(family="Consolas", size=12),
                                           text_color="#ff8080")
        self.p2_incidents.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        for tb in (self.p2_tracks, self.p2_incidents):
            tb.configure(state="disabled")

    def _build_tab3(self, tab):
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)
        bar = ctk.CTkFrame(tab, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        self.hist_table = ctk.StringVar(value=TABLES[0])
        ctk.CTkSegmentedButton(bar, values=list(TABLES), variable=self.hist_table,
                               command=lambda _v: self._refresh_history()).pack(side="left")
        ctk.CTkButton(bar, text="Actualizar", width=100, command=self._refresh_history).pack(side="left", padx=8)
        ctk.CTkButton(bar, text="Exportar todo a CSV", command=self._export_csv).pack(side="left")
        self.hist_box = ctk.CTkTextbox(tab, font=ctk.CTkFont(family="Consolas", size=12), wrap="none")
        self.hist_box.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)

    # ============================ Modelo =================================
    def _load_model(self, model_path, overrides):
        try:
            from detector import EPPDetector
            det = EPPDetector(model_path, **overrides)
            self.events.put(("model", True, f"Modelo: {det.model_path.name} · {det.device}", det))
        except Exception as exc:
            log.exception("No se pudo cargar el modelo")
            self.events.put(("model", False, str(exc), None))

    # ========================= Control de hilos ==========================
    def _start_worker(self, mode: str) -> bool:
        if self.detector is None:
            messagebox.showwarning("Modelo", "El modelo YOLO aún no está cargado.")
            return False
        if self.worker and self.worker.is_alive() and self.worker.mode == mode:
            return True
        self._stop_worker()
        self.worker = VisionWorker(self, self.source_var.get(), mode)
        self.worker.start()
        return True

    def _stop_worker(self):
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=3)
            self.worker = None

    def put_frame(self, mode, img, info):
        """Llamado desde el hilo de visión: conserva solo el frame más reciente."""
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait((mode, img, info))

    def _on_tab_change(self):
        tab = self.tabs.get()
        if self.worker and ((tab == TAB1 and self.worker.mode != FASE1) or
                            (tab == TAB2 and self.worker.mode != FASE2) or tab == TAB3):
            self._stop_worker()
        if tab == TAB3:
            self._refresh_history()

    def _pick_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Todos", "*.*")])
        if path:
            self.source_var.set(path)
            self._stop_worker()

    # ============================== Fase 1 ===============================
    def _update_required_lbl(self):
        req = R.required_epp(self.act_var.get())
        self.req_lbl.configure(text="EPP exigido: " + R.missing_to_text(req))

    def _start_phase1(self):
        nombre, nro = self.name_entry.get().strip(), self.id_entry.get().strip()
        if len(nombre) < 3 or not nro:
            messagebox.showwarning("Registro", "Ingrese el nombre completo y el número de identificación.")
            return
        if not self._start_worker(FASE1):
            return
        with self.p1_lock:
            self.p1_person = (nombre, nro, self.act_var.get())
            self.p1_start_request = self.act_var.get()
        self._set_p1_state("VERIFICANDO…", "orange")
        self._set_missing(())
        self.voice.say("Iniciando verificación. Mantenga la posición frente a la cámara.", key="p1:start")

    def _cancel_phase1(self):
        with self.p1_lock:
            self.validator.cancel()
            self.p1_start_request = None
        self._set_p1_state("EN ESPERA", "gray70")
        self.p1_progress.set(0)

    def _set_p1_state(self, text, color):
        self.p1_state_lbl.configure(text=text, text_color=color)

    def _set_missing(self, missing):
        self.p1_missing.configure(state="normal")
        self.p1_missing.delete("1.0", "end")
        for m in missing:
            self.p1_missing.insert("end", f"✗ {C.DISPLAY_NAMES.get(m, m)}\n")
        self.p1_missing.configure(state="disabled")

    def _render_p1_status(self, st: R.Phase1Status):
        if st.final:
            return  # lo maneja _on_p1_event
        if st.state == R.P1_EVALUATING:
            self.p1_progress.set(st.progress)
            self.p1_msg_lbl.configure(text=st.message)
            if st.missing:
                self._set_p1_state("NO APTO", "#ff4040")
            else:
                self._set_p1_state("VERIFICANDO…", "orange")
            self._set_missing(st.missing)

    def _on_p1_event(self, st: R.Phase1Status):
        if self.p1_person is None:
            return
        nombre, nro, act = self.p1_person
        if st.attempt_failed and st.missing:
            txt = R.missing_to_text(st.missing)
            self.voice.say(f"No apto. Falta {txt}", key=f"p1:{txt}")  # cooldown interno
            now = time.monotonic()
            if now - self._p1_alert_last.get(txt, -1e9) >= C.AUDIO["cooldown_s"]:
                self._p1_alert_last[txt] = now
                self.db.insert_alerta_fase1(nombre, nro, act, st.missing)
        if st.final and st.session != self._handled_session:
            self._handled_session = st.session
            estado = "APTO" if st.state == R.P1_APTO else "NO APTO"
            rid = self.db.insert_registro(nombre, nro, act, estado, st.missing)
            if estado == "APTO":
                self._set_p1_state("APTO PARA TRABAJAR", "#3ddc5f")
                self.p1_progress.set(1)
                self._set_missing(())
                self.p1_msg_lbl.configure(text=f"Registro #{rid} guardado · {nombre} · {act}")
                self.voice.say("Apto para trabajar", key=f"p1:ok:{st.session}", force=True)
            else:
                self._set_p1_state("NO APTO", "#ff4040")
                self.p1_progress.set(0)
                self._set_missing(st.missing)
                self.p1_msg_lbl.configure(text=f"{st.message}. Registro #{rid} guardado.")
                self.voice.say(f"No apto. {st.message}. Falta {R.missing_to_text(st.missing)}",
                               key=f"p1:fail:{st.session}", force=True)

    # ============================== Fase 2 ===============================
    def _start_phase2(self):
        self._start_worker(FASE2)

    def _render_p2_panel(self, summary):
        now = time.monotonic()
        if now - self._last_panel_update < 0.25:
            return
        self._last_panel_update = now
        bad = sum(1 for s, _ in summary if s == "INFRACCION_CONFIRMADA")
        self.p2_counts.configure(text=f"Personas: {len(summary)} | Infracciones activas: {bad} | "
                                      f"Incidentes: {self._incident_count}",
                                 text_color="#ff6060" if bad else "white")
        self.p2_tracks.configure(state="normal")
        self.p2_tracks.delete("1.0", "end")
        self.p2_tracks.insert("end", "\n".join(line for _, line in summary) or "Sin personas en cámara")
        self.p2_tracks.configure(state="disabled")

    def _on_incident(self, inc_id, ev, path):
        self._incident_count += 1
        line = (f"#{inc_id} {ev.timestamp:%H:%M:%S} ID {ev.track_id} [{ev.activity}] "
                f"{ev.event_type}\n   falta: {ev.missing_text} · {path}\n")
        self.p2_incidents.configure(state="normal")
        self.p2_incidents.insert("1.0", line)
        self.p2_incidents.configure(state="disabled")

    # ============================= Historial =============================
    def _refresh_history(self):
        rows = self.db.fetch(self.hist_table.get(), limit=200)
        self.hist_box.delete("1.0", "end")
        if not rows:
            self.hist_box.insert("end", "Sin registros.")
            return
        cols = list(rows[0])
        widths = {c: min(40, max(len(c), *(len(str(r[c])) for r in rows))) for c in cols}
        self.hist_box.insert("end", " | ".join(c.ljust(widths[c]) for c in cols) + "\n")
        self.hist_box.insert("end", "-+-".join("-" * widths[c] for c in cols) + "\n")
        for r in rows:
            self.hist_box.insert("end", " | ".join(str(r[c])[:40].ljust(widths[c]) for c in cols) + "\n")

    def _export_csv(self):
        paths = self.db.export_all()
        messagebox.showinfo("Exportación CSV", "Archivos generados:\n" + "\n".join(str(p) for p in paths))

    # ============================ Bucle GUI ==============================
    def _show(self, label: ctk.CTkLabel, bgr):
        cw, ch = label.container.winfo_width(), label.container.winfo_height()
        if cw < 50 or ch < 50:
            return
        h, w = bgr.shape[:2]
        s = min(cw / w, ch / h)
        size = (max(1, int(w * s)), max(1, int(h * s)))
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cimg = ctk.CTkImage(light_image=img, dark_image=img, size=size)
        self._imgs[id(label)] = cimg  # evitar que el GC libere la imagen
        label.configure(image=cimg, text="")

    def _poll(self):
        try:
            mode, img, info = self.frames.get_nowait()
            if mode == FASE1:
                self._show(self.video1, img)
                self._render_p1_status(info)
            else:
                self._show(self.video2, img)
                self._render_p2_panel(info)
        except queue.Empty:
            pass

        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break
            kind = ev[0]
            if kind == "p1":
                self._on_p1_event(ev[1])
            elif kind == "incident":
                self._on_incident(*ev[1:])
            elif kind == "model":
                ok, msg, det = ev[1:]
                if ok:
                    self.detector = det
                    self.model_lbl.configure(text=msg, text_color="#3ddc5f")
                    self.start_btn.configure(state="normal")
                    self.start2_btn.configure(state="normal")
                else:
                    self.model_lbl.configure(text="Modelo no disponible", text_color="#ff4040")
                    messagebox.showerror("Modelo YOLO", msg)
            elif kind == "error":
                self._stop_worker()
                messagebox.showerror("Video", ev[1])
        self.after(15, self._poll)

    def _on_close(self):
        self._stop_worker()
        self.voice.shutdown()
        self.recorder.shutdown()
        self.recorder._thread.join(timeout=3)
        self.db.close()
        self.destroy()


def main():
    ap = argparse.ArgumentParser(description="Control y vigilancia de EPP con YOLO")
    ap.add_argument("--model", default=None, help=f"Pesos .pt (por defecto {C.MODEL_PATH})")
    ap.add_argument("--source", default=C.DEFAULT_SOURCE, help="Índice de webcam o ruta de video")
    ap.add_argument("--imgsz", type=int, default=None, help="Resolución de inferencia (960 / 1280)")
    ap.add_argument("--no-roi", action="store_true", help="Desactivar la inferencia por recortes")
    ap.add_argument("--tracker", choices=("bytetrack", "botsort"), default=C.TRACKER["type"])
    ap.add_argument("--no-voice", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    overrides = {}
    if args.imgsz:
        overrides["imgsz"] = args.imgsz
    if args.no_roi:
        overrides["use_roi"] = False
    app = EPPApp(args.model, args.source, voice=not args.no_voice,
                 detector_overrides=overrides, tracker_kind=args.tracker)
    app.mainloop()


if __name__ == "__main__":
    main()

"""
database.py — Persistencia SQLite + exportación CSV.

Tablas:
  registros_ingreso : cada verificación de Fase 1 (APTO / NO APTO).
  alertas_fase1     : cada intento fallido durante la verificación (qué faltó).
  incidentes        : infracciones confirmadas de Fase 2 con ruta a la evidencia.

IncidentRecorder guarda la captura de evidencia y el registro en un hilo propio
para que la escritura a disco no bloquee el bucle de video.
"""
from __future__ import annotations

import csv
import logging
import queue
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

import config as C

log = logging.getLogger(__name__)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS registros_ingreso (
    id_registro         INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre              TEXT NOT NULL,
    nro_identificacion  TEXT NOT NULL,
    actividad           TEXT NOT NULL CHECK (actividad IN ('{C.ACT_CORTE}', '{C.ACT_SOLDADURA}')),
    fecha_hora          TEXT NOT NULL,
    estado              TEXT NOT NULL CHECK (estado IN ('APTO', 'NO APTO')),
    elementos_faltantes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS alertas_fase1 (
    id_alerta           INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre              TEXT NOT NULL,
    nro_identificacion  TEXT NOT NULL,
    actividad           TEXT NOT NULL,
    fecha_hora          TEXT NOT NULL,
    elementos_faltantes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS incidentes (
    id_incidente        INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id            INTEGER NOT NULL,
    fecha_hora          TEXT NOT NULL,
    actividad_inferida  TEXT NOT NULL CHECK (actividad_inferida IN
                        ('{C.ACT_CORTE}', '{C.ACT_SOLDADURA}', '{C.ACT_BASE}')),
    herramienta_detectada TEXT NOT NULL,
    epp_faltante        TEXT NOT NULL,
    tipo_evento         TEXT NOT NULL,
    ruta_evidencia      TEXT
);
CREATE INDEX IF NOT EXISTS idx_reg_id ON registros_ingreso (nro_identificacion);
CREATE INDEX IF NOT EXISTS idx_inc_fecha ON incidentes (fecha_hora);
"""
TABLES = ("registros_ingreso", "alertas_fase1", "incidentes")


def _now_str(dt: datetime | None = None) -> str:
    return (dt or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


def _join(items: Sequence[str]) -> str:
    return ", ".join(C.DISPLAY_NAMES.get(i, i) for i in items)


class EPPDatabase:
    def __init__(self, path: str | Path = C.DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def _insert(self, sql: str, params: tuple) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return int(cur.lastrowid)

    # --- Fase 1 ---------------------------------------------------------
    def insert_registro(self, nombre: str, nro_id: str, actividad: str, estado: str,
                        faltantes: Sequence[str] = ()) -> int:
        return self._insert(
            "INSERT INTO registros_ingreso (nombre, nro_identificacion, actividad, fecha_hora, "
            "estado, elementos_faltantes) VALUES (?, ?, ?, ?, ?, ?)",
            (nombre.strip(), nro_id.strip(), actividad, _now_str(), estado, _join(faltantes)))

    def insert_alerta_fase1(self, nombre: str, nro_id: str, actividad: str,
                            faltantes: Sequence[str]) -> int:
        return self._insert(
            "INSERT INTO alertas_fase1 (nombre, nro_identificacion, actividad, fecha_hora, "
            "elementos_faltantes) VALUES (?, ?, ?, ?, ?)",
            (nombre.strip(), nro_id.strip(), actividad, _now_str(), _join(faltantes)))

    # --- Fase 2 ---------------------------------------------------------
    def insert_incidente(self, track_id: int, fecha: datetime, actividad: str, herramienta: str,
                         faltantes: Sequence[str], tipo_evento: str, ruta: str | None) -> int:
        return self._insert(
            "INSERT INTO incidentes (track_id, fecha_hora, actividad_inferida, herramienta_detectada, "
            "epp_faltante, tipo_evento, ruta_evidencia) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (int(track_id), _now_str(fecha), actividad, herramienta, _join(faltantes), tipo_evento, ruta))

    # --- Consultas / exportación ----------------------------------------
    def fetch(self, table: str, limit: int = 50) -> list[dict]:
        if table not in TABLES:
            raise ValueError(table)
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM {table} ORDER BY 1 DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def export_csv(self, table: str, out_path: str | Path) -> Path:
        if table not in TABLES:
            raise ValueError(table)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            cur = self._conn.execute(f"SELECT * FROM {table} ORDER BY 1")
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:  # BOM => Excel abre tildes bien
            w = csv.writer(f, delimiter=";")
            w.writerow(cols)
            w.writerows(rows)
        return out_path

    def export_all(self, out_dir: str | Path = C.EXPORT_DIR) -> list[Path]:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return [self.export_csv(t, Path(out_dir) / f"{t}_{stamp}.csv") for t in TABLES]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class IncidentRecorder:
    """Guarda evidencia (JPG) + registro SQLite en segundo plano."""

    def __init__(self, db: EPPDatabase, evidence_dir: str | Path = C.EVIDENCE_DIR,
                 on_saved: Callable[[int, object, str], None] | None = None):
        self.db = db
        self.dir = Path(evidence_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.on_saved = on_saved
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._thread = threading.Thread(target=self._worker, name="IncidentRecorder", daemon=True)
        self._thread.start()

    def record(self, event, frame: np.ndarray) -> None:
        try:
            self._q.put_nowait((event, frame.copy()))
        except queue.Full:
            log.error("Cola de incidentes llena: se descarta el incidente del ID %s", event.track_id)

    def _evidence_path(self, ts: datetime) -> Path:
        base = f"incidente_{ts.strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
        path, k = self.dir / f"{base}.jpg", 1
        while path.exists():
            path, k = self.dir / f"{base}_{k}.jpg", k + 1
        return path

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            event, frame = item
            path = self._evidence_path(event.timestamp)
            ok = cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rel = None
            if ok:  # ruta relativa estilo 'evidencias/incidente_<timestamp>.jpg'
                rel = (path.relative_to(C.BASE_DIR).as_posix() if path.is_relative_to(C.BASE_DIR)
                       else path.as_posix())
            try:
                inc_id = self.db.insert_incidente(event.track_id, event.timestamp, event.activity,
                                                  event.tool, event.missing, event.event_type, rel)
            except Exception as exc:
                log.exception("No se pudo guardar el incidente: %s", exc)
                continue
            if self.on_saved:
                self.on_saved(inc_id, event, rel or "")

    def shutdown(self) -> None:
        self._q.put(None)

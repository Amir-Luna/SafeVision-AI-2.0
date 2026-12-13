"""
config.py — Configuración central del sistema de control de EPP.

Contiene:
  * Rutas del proyecto (modelo, base de datos, evidencias, exportes).
  * Clases del modelo YOLO (orden EXACTO del dataset).
  * Matriz normativa CERRADA del laboratorio (inmutable en tiempo de ejecución).
  * Zonas anatómicas para asociar cada EPP/herramienta a su trabajador.
  * Umbrales de confianza por clase, parámetros del detector y del tracker.
  * Tiempos de validación (Fase 1) y de confirmación de infracciones (Fase 2).

Todos los demás módulos importan desde aquí: modificar una regla o un umbral
solo requiere tocar este archivo.
"""
from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

# ---------------------------------------------------------------------------
# 1. RUTAS
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
EVIDENCE_DIR = BASE_DIR / "evidencias"
EXPORT_DIR = BASE_DIR / "exportes"
DB_PATH = BASE_DIR / "registros" / "epp_laboratorio.db"

# Pesos entrenados con train_eval.py (se copian aquí automáticamente al terminar).
MODEL_PATH = MODELS_DIR / "epp_yolo_best.pt"
DATASET_YAML = DATA_DIR / "epp_dataset.yaml"

# ---------------------------------------------------------------------------
# 2. CLASES DEL MODELO (el orden debe coincidir con data/epp_dataset.yaml)
# ---------------------------------------------------------------------------
CLASS_NAMES: tuple[str, ...] = (
    "persona",                # 0  sujeto
    "camisa_trabajo",         # 1  vestimenta base
    "pantalon_jean",          # 2  vestimenta base
    "guantes_corte",          # 3  EPP corte
    "gafas_seguridad",        # 4  EPP corte
    "guantes_soldadura",      # 5  EPP soldadura
    "mascara_soldadura",      # 6  EPP soldadura
    "mano_desnuda",           # 7  clase NEGATIVA crítica (ausencia de guante)
    "herramienta_corte",      # 8  amoladora / esmeril / cortadora
    "herramienta_soldadura",  # 9  porta-electrodo / antorcha
)

PERSON_CLASS = "persona"
BARE_HAND_CLASS = "mano_desnuda"
GLOVE_CLASSES = frozenset({"guantes_corte", "guantes_soldadura"})
EPP_CLASSES = frozenset({
    "camisa_trabajo", "pantalon_jean", "guantes_corte", "gafas_seguridad",
    "guantes_soldadura", "mascara_soldadura",
})
# Herramienta -> actividad que implica
TOOL_TO_ACTIVITY = MappingProxyType({
    "herramienta_corte": "Corte",
    "herramienta_soldadura": "Soldadura",
})
TOOL_CLASSES = frozenset(TOOL_TO_ACTIVITY)

# ---------------------------------------------------------------------------
# 3. MATRIZ NORMATIVA ÚNICA DEL LABORATORIO (diccionario cerrado / inmutable)
# ---------------------------------------------------------------------------
ACT_BASE = "Base"            # sin herramienta en mano (EPP mínimo)
ACT_CORTE = "Corte"
ACT_SOLDADURA = "Soldadura"

# Fase 1 solo permite elegir entre estas dos actividades.
PHASE1_ACTIVITIES: tuple[str, ...] = (ACT_CORTE, ACT_SOLDADURA)

# Tuplas ordenadas => los mensajes siempre listan los elementos en el mismo orden.
EPP_RULES = MappingProxyType({
    ACT_BASE: ("camisa_trabajo", "pantalon_jean"),
    ACT_CORTE: ("guantes_corte", "gafas_seguridad", "camisa_trabajo", "pantalon_jean"),
    ACT_SOLDADURA: ("guantes_soldadura", "mascara_soldadura", "camisa_trabajo", "pantalon_jean"),
})

# Nombres legibles (GUI, voz, base de datos).
DISPLAY_NAMES = MappingProxyType({
    "persona": "persona",
    "camisa_trabajo": "camisa de trabajo",
    "pantalon_jean": "pantalón jean",
    "guantes_corte": "guantes de corte",
    "gafas_seguridad": "gafas de seguridad",
    "guantes_soldadura": "guantes de soldadura",
    "mascara_soldadura": "máscara de soldadura",
    "mano_desnuda": "mano desnuda",
    "herramienta_corte": "herramienta de corte",
    "herramienta_soldadura": "herramienta de soldadura",
})

# Tipos de evento de Fase 2 (texto exacto guardado en SQLite).
EVENT_TOOL_ACTIVE = "Retiro de EPP con herramienta activa"
EVENT_BASE = "Incumplimiento de vestimenta mínima"

# ---------------------------------------------------------------------------
# 4. ZONAS ANATÓMICAS (fracciones del bbox de la persona: x0, y0, x1, y1)
#    Valores < 0 o > 1 permiten que la zona sobresalga del recuadro
#    (brazos extendidos sosteniendo una amoladora, máscara levantada, etc.).
# ---------------------------------------------------------------------------
ANATOMICAL_ZONES = MappingProxyType({
    "cabeza": (-0.10, -0.08, 1.10, 0.30),
    "torso": (-0.05, 0.12, 1.05, 0.68),
    "piernas": (-0.05, 0.42, 1.05, 1.05),
    "manos": (-0.50, 0.12, 1.50, 0.98),
})
ZONE_OF_CLASS = MappingProxyType({
    "gafas_seguridad": "cabeza",
    "mascara_soldadura": "cabeza",
    "camisa_trabajo": "torso",
    "pantalon_jean": "piernas",
    "guantes_corte": "manos",
    "guantes_soldadura": "manos",
    "mano_desnuda": "manos",
    "herramienta_corte": "manos",
    "herramienta_soldadura": "manos",
})
# Puntaje mínimo de asociación (contención en la zona) para vincular un objeto.
ASSOCIATION_MIN_SCORE = 0.35

# ---------------------------------------------------------------------------
# 5. UMBRALES DE CONFIANZA (por clase). Ajustar con el reporte de train_eval.py
#    (sugiere el umbral que maximiza F1 de cada clase).
# ---------------------------------------------------------------------------
MODEL_BASE_CONF = 0.20          # umbral que se pasa a YOLO (luego se filtra por clase)
CONF_THRESHOLDS = MappingProxyType({
    "persona": 0.45,
    "camisa_trabajo": 0.40,
    "pantalon_jean": 0.40,
    "guantes_corte": 0.35,
    "gafas_seguridad": 0.35,
    "guantes_soldadura": 0.35,
    "mascara_soldadura": 0.40,
    "mano_desnuda": 0.40,
    "herramienta_corte": 0.40,
    "herramienta_soldadura": 0.40,
})

# ---------------------------------------------------------------------------
# 6. DETECTOR
# ---------------------------------------------------------------------------
DETECTOR = MappingProxyType({
    "imgsz": 960,              # inferencia en alta resolución (960 o 1280)
    "iou_nms": 0.50,
    "max_det": 300,
    "device": None,            # None = auto (cuda:0 si existe, si no cpu)
    "half": True,              # FP16 solo si hay GPU
    # --- Inferencia sobre recortes (ROI) por persona ---
    "use_roi": True,
    "roi_imgsz": 640,
    "roi_margin": 0.20,        # expansión del recorte (manos/herramientas fuera del bbox)
    "roi_min_person_px": 80,   # no recortar personas diminutas
    "roi_max_persons": 6,      # límite para no hundir los FPS
    "roi_interval": 1,         # 1 = ROI en cada frame; 2 = cada dos frames, etc.
})

# ---------------------------------------------------------------------------
# 7. TRACKER (ByteTrack / BoT-SORT de Ultralytics)
# ---------------------------------------------------------------------------
TRACKER = MappingProxyType({
    "type": "bytetrack",        # "bytetrack" | "botsort"
    "frame_rate": 30,
    "overrides": {              # sobrescribe valores del YAML oficial
        "track_high_thresh": 0.45,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.50,
        "track_buffer": 60,     # frames que un ID sobrevive oculto (IDs persistentes)
        "match_thresh": 0.80,
    },
})

# ---------------------------------------------------------------------------
# 8. TIEMPOS Y FILTROS TEMPORALES
# ---------------------------------------------------------------------------
# --- Fase 1 ---
PHASE1_WINDOW_S = 3.0           # ventana de validación (rango normativo 2.5 – 3.0 s)
PHASE1_MIN_OK_RATIO = 0.80      # >= 80 % de frames con el 100 % del EPP
PHASE1_MIN_FRAMES = 6           # frames mínimos en la ventana para decidir
PHASE1_ABSENCE_RESET_S = 0.5    # fuera de cuadro más de esto => reinicia el conteo
PHASE1_TIMEOUT_S = 20.0         # sin aprobar en este tiempo => NO APTO definitivo

# --- Fase 2 ---
PHASE2_CONFIRM_S = 2.5          # persistencia para confirmar infracción
PHASE2_RECOVERY_S = 1.0         # conformidad continua para volver a CONFORME (histéresis)
PHASE2_NEW_TRACK_GRACE_S = 0.7  # no evaluar personas recién aparecidas
PHASE2_TRACK_LOST_S = 2.0       # eliminar estado de IDs no vistos en este tiempo
PHASE2_INCIDENT_REPEAT_S = 30.0 # re-registrar si la infracción sigue activa

# Filtro de presencia por elemento (histéresis sobre ventana deslizante).
PRESENCE_WINDOW_S = 0.8
PRESENCE_ON_RATIO = 0.50        # pasa a "presente" si se detecta en >= 50 % de la ventana
PRESENCE_OFF_RATIO = 0.20       # pasa a "ausente" si cae a <= 20 %
TOOL_ON_RATIO = 0.40            # herramienta "en mano"
TOOL_HOLD_S = 1.5               # mantener la actividad inferida si la herramienta se ocluye

# Si la persona está cortada por el borde inferior, el pantalón no es observable.
LEGS_MIN_ASPECT = 1.6           # alto/ancho mínimo para considerar piernas visibles

# ---------------------------------------------------------------------------
# 9. ALERTAS
# ---------------------------------------------------------------------------
AUDIO = MappingProxyType({
    "enabled": True,
    "rate": 170,                # palabras por minuto (pyttsx3)
    "volume": 1.0,
    "cooldown_s": 6.0,          # mismo mensaje no se repite antes de esto
    "beep_on_incident": True,
    "voice_hint": ("es", "spanish", "español", "sabina", "helena", "laura"),
})

# Colores BGR del HUD
COLOR_OK = (60, 200, 60)
COLOR_WARN = (0, 190, 255)
COLOR_BAD = (40, 40, 235)
COLOR_INFO = (230, 230, 230)

# ---------------------------------------------------------------------------
# 10. VIDEO
# ---------------------------------------------------------------------------
CAMERA_RESOLUTION = (1280, 720)
DEFAULT_SOURCE = "0"            # índice de webcam o ruta a video


def _validate_config() -> None:
    """Falla rápido si la matriz normativa referencia clases inexistentes."""
    known = set(CLASS_NAMES)
    for act, items in EPP_RULES.items():
        unknown = set(items) - known
        if unknown:
            raise ValueError(f"Regla '{act}' referencia clases desconocidas: {unknown}")
    for cls in CLASS_NAMES:
        if cls not in CONF_THRESHOLDS or cls not in DISPLAY_NAMES:
            raise ValueError(f"Falta umbral o nombre legible para la clase '{cls}'")
        if cls != PERSON_CLASS and cls not in ZONE_OF_CLASS:
            raise ValueError(f"La clase '{cls}' no tiene zona anatómica asignada")
    if not 2.5 <= PHASE1_WINDOW_S <= 3.0:
        raise ValueError("PHASE1_WINDOW_S debe estar entre 2.5 y 3.0 s")


_validate_config()

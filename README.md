# Control y vigilancia de EPP con YOLO — Laboratorio de mecanizado y soldadura

Aplicación modular en Python con Ultralytics YOLO (v8 / 11) para:

- **Fase 1. Registro y validación antes del ingreso.** El trabajador se registra, elige **Corte** o **Soldadura** y se le verifica durante 3 s frente a la cámara.
- **Fase 2. Vigilancia continua de varias personas.** Se sigue a 3 o más personas con un `track_id` persistente. El EPP exigido cambia según la herramienta que cada una tenga en la mano. Las infracciones confirmadas quedan registradas con una foto de evidencia.

## Estructura

```
EPP_Vision/
├── config.py            # matriz normativa cerrada, clases, zonas, umbrales, tiempos, rutas
├── detector.py          # YOLO en cuadro completo (imgsz 960/1280) + recortes (ROI) por persona + NMS
├── tracker_manager.py   # ByteTrack/BoT-SORT, asociación por zonas, histéresis, máquina de estados
├── rules_engine.py      # evaluación normativa y validador temporal de Fase 1
├── alerts.py            # voz/pitidos en un hilo propio + HUD sobre el video (OpenCV)
├── database.py          # SQLite (3 tablas) + exportación CSV + guardado de evidencias en segundo plano
├── main_app.py          # GUI CustomTkinter: Fase 1, Fase 2 e Historial
├── train_eval.py        # revisión del dataset, aumentación, entrenamiento y validación (≥ 0.85)
├── requirements.txt
├── data/epp_dataset.yaml
├── datasets/epp/{images,labels}/{train,val,test}/   # su dataset (formato YOLO)
├── models/epp_yolo_best.pt       # se genera al entrenar
├── evidencias/                   # incidente_<timestamp>.jpg
├── registros/epp_laboratorio.db
├── exportes/                     # CSV
└── tests/test_logic.py           # pruebas de reglas, Fase 1, asociación y máquina de estados
```

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Con GPU NVIDIA instale antes torch con CUDA (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
```

## Matriz normativa (`config.EPP_RULES`)

| Actividad | Disparador en Fase 2 | EPP exigido |
|---|---|---|
| Base | sin herramienta en la mano | camisa_trabajo, pantalon_jean |
| Corte | `herramienta_corte` en la mano | guantes_corte, gafas_seguridad, camisa_trabajo, pantalon_jean |
| Soldadura | `herramienta_soldadura` en la mano | guantes_soldadura, mascara_soldadura, camisa_trabajo, pantalon_jean |

Si aparece `mano_desnuda` mientras la actividad exige guantes, se marca la falta del guante aunque se detecte un guante en la otra mano.

## Clases del modelo (10)

`persona, camisa_trabajo, pantalon_jean, guantes_corte, gafas_seguridad, guantes_soldadura, mascara_soldadura, mano_desnuda, herramienta_corte, herramienta_soldadura`

### Guía de etiquetado (clave para superar el 85 %)
- **persona**: el cuerpo completo que se ve, incluidos los brazos.
- **camisa_trabajo / pantalon_jean**: la prenda entera. No etiquete camisas o pantalones que no sean de trabajo. Agregue ejemplos negativos sin etiqueta (poleras, buzos, pantalones de tela).
- **guantes_\***: una caja por mano enguantada. Hace falta mucha variedad entre guantes de corte (tejido o anticorte) y de soldadura (cuero, de puño largo), porque es la confusión más probable.
- **mano_desnuda**: una caja por cada mano sin guante. Es la clase negativa crítica.
- **gafas_seguridad / mascara_soldadura**: incluya la máscara levantada y la bajada. La máscara bajada tapa las gafas, y está bien así.
- **herramienta_\***: etiquétela tanto en la mano como apoyada. La regla de «en mano» la decide la asociación por zonas, no la etiqueta.
- Grabe con la iluminación del taller: arcos de soldadura, chispas, contraluz y personas a 2–6 m. Apunte a **≥ 300–500 instancias por clase** y separe train/val/test por sesión de grabación, no por frame, para no inflar las métricas.

## Entrenamiento y validación

```powershell
python train_eval.py --mode check                       # imágenes e instancias por clase
python train_eval.py --mode augment --aug-copies 1      # desenfoque de movimiento, iluminación, oclusiones (offline)
python train_eval.py --mode train --model yolo11s.pt --imgsz 1280 --epochs 200
python train_eval.py --mode train --p2 --model yolov8s.pt  # alternativa con cabeza P2 para objetos muy pequeños
python train_eval.py --mode eval --split test           # reporte P/R/mAP50 por clase + matriz de confusión
```

El reporte genera `runs/eval_*/reporte_metricas.json`, `matriz_confusion.csv` y los gráficos de Ultralytics. Devuelve el código de salida 1 si no se alcanza **P ≥ 0.85, R ≥ 0.85 y mAP@50 ≥ 0.85**. También propone un `conf*` por clase (el umbral de máximo F1) para copiar en `config.CONF_THRESHOLDS`, y muestra P/R con los umbrales actuales.

Los pesos finales se copian a `models/epp_yolo_best.pt`.

## Ejecución

```powershell
python main_app.py                              # webcam 0
python main_app.py --source C:\videos\taller.mp4
python main_app.py --imgsz 1280 --tracker botsort
python main_app.py --no-roi                     # más FPS en CPU (menos recall en objetos pequeños)
```

### Fase 1
1. Ingrese el nombre, el número de identificación y la actividad (Corte o Soldadura).
2. **Iniciar verificación**: el trabajador debe tener el 100 % del EPP en al menos el 80 % de los frames durante 3 s.
3. Si falta algo, el estado pasa a **NO APTO** (en rojo) con la lista de lo que falta y un aviso de voz (con cooldown), y el conteo se reinicia. Lo mismo ocurre si la persona sale de cuadro más de 0,5 s.
4. Se guarda en `registros_ingreso`: **APTO** al aprobar, o **NO APTO** si pasan 20 s sin aprobar. Cada intento fallido se guarda además en `alertas_fase1`.

### Fase 2
- Estados por `track_id`: `CONFORME → ADVERTENCIA → INFRACCION_CONFIRMADA`. La infracción se confirma cuando la falta dura más de 2,5 s. Para volver a CONFORME hace falta 1 s seguido de cumplimiento.
- Si la herramienta se tapa un momento, la actividad inferida se mantiene 1,5 s, y cada EPP tiene su propio filtro contra el parpadeo de las detecciones.
- Al confirmarse una infracción: el recuadro se pone en rojo con el EPP que falta, el borde del video parpadea, suena un pitido con aviso de voz, y se guarda en `incidentes` la foto `evidencias/incidente_<timestamp>.jpg`.

## Pruebas

```powershell
python -m pytest tests -q
```

## Ajustes de rendimiento
- GPU: imgsz 1280 con ROI llega a tiempo real con 3 personas en una RTX de gama media.
- CPU: use `--imgsz 640 --no-roi` o `roi_interval: 2` en `config.DETECTOR`.
- Si en la cámara se confunden personas cercanas, ajuste las zonas en `config.ANATOMICAL_ZONES` y `ASSOCIATION_MIN_SCORE`.

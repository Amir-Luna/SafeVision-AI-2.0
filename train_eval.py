"""
train_eval.py — Entrenamiento y validación del modelo YOLO de EPP.

Optimizado para objetos pequeños (manos, guantes, gafas, herramientas):
  * imgsz 1280 por defecto (más píxeles por objeto pequeño).
  * Opción --p2: cabeza de detección P2 (stride 4) para objetos diminutos.
  * Aumentación online (Ultralytics): HSV fuerte (iluminación), escala,
    traslación, mosaic, mixup.
  * Aumentación OFFLINE (--mode augment, albumentations): desenfoque de
    movimiento, brillo/contraste/gamma, sombras, ruido de sensor y
    oclusiones parciales (CoarseDropout).
  * Evaluación: Precision, Recall, mAP@50 global y por clase, matriz de
    confusión (PNG + CSV), confusiones más frecuentes y umbral de confianza
    sugerido por clase (máximo F1) para copiar a config.CONF_THRESHOLDS.
    Criterio de aceptación: P >= 0.85, R >= 0.85, mAP@50 >= 0.85.

Ejemplos:
    python train_eval.py --mode check
    python train_eval.py --mode augment --aug-copies 1
    python train_eval.py --mode train --model yolo11s.pt --imgsz 1280 --epochs 200
    python train_eval.py --mode train --p2 --model yolov8s.pt
    python train_eval.py --mode eval --weights models/epp_yolo_best.pt --split test
    python train_eval.py --mode all
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

import config as C

TARGET = 0.85
RUNS_DIR = C.BASE_DIR / "runs"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Hiperparámetros orientados a objetos pequeños y condiciones de taller.
TRAIN_HYP = dict(
    optimizer="AdamW", lr0=0.001, lrf=0.01, cos_lr=True, warmup_epochs=3,
    weight_decay=0.0005, patience=40,
    # Iluminación (chispas de soldadura, sombras, contraluz)
    hsv_h=0.015, hsv_s=0.60, hsv_v=0.50,
    # Geometría moderada: no deformar en exceso objetos pequeños
    degrees=5.0, translate=0.10, scale=0.50, shear=2.0, perspective=0.0005,
    fliplr=0.5, flipud=0.0,
    mosaic=1.0, close_mosaic=15, mixup=0.10, copy_paste=0.0,
    # Pérdidas: algo más de peso a clasificación (clases parecidas: guantes corte/soldadura)
    box=7.5, cls=0.7, dfl=1.5,
    plots=True, seed=0, deterministic=False,
)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def resolve_dataset_yaml(data_yaml: Path) -> tuple[Path, dict]:
    """Convierte 'path' relativo (respecto al YAML) en absoluto y verifica las clases."""
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    cfg["path"] = str(root)
    names = cfg["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    if tuple(names) != C.CLASS_NAMES:
        sys.exit(f"[ERROR] Las clases del dataset {names} no coinciden con config.CLASS_NAMES {C.CLASS_NAMES}")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out = RUNS_DIR / "dataset_resuelto.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out, cfg


def split_dirs(cfg: dict, split: str) -> tuple[Path, Path] | None:
    rel = cfg.get(split)
    if not rel:
        return None
    img_dir = Path(cfg["path"]) / rel
    parts = list(img_dir.parts)
    if "images" not in parts:
        sys.exit(f"[ERROR] La ruta '{img_dir}' debe contener una carpeta 'images' (convención YOLO)")
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"  # última aparición
    return img_dir, Path(*parts)


def check_dataset(cfg: dict) -> None:
    """Imágenes e instancias por clase y split; alerta de clases con pocos ejemplos."""
    print("\n=== Revisión del dataset ===")
    for split in ("train", "val", "test"):
        dirs = split_dirs(cfg, split)
        if not dirs or not dirs[0].exists():
            print(f"  {split:<5}: (no definido / no existe)")
            continue
        img_dir, lbl_dir = dirs
        imgs = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT]
        counts, empty, missing_lbl = Counter(), 0, 0
        for im in imgs:
            lbl = lbl_dir / im.relative_to(img_dir).with_suffix(".txt")
            if not lbl.exists():
                missing_lbl += 1
                continue
            rows = [r.split() for r in lbl.read_text().splitlines() if r.strip()]
            empty += not rows
            counts.update(int(r[0]) for r in rows)
        print(f"  {split:<5}: {len(imgs)} imágenes | sin etiqueta: {missing_lbl} | fondo: {empty}")
        for i, n in enumerate(C.CLASS_NAMES):
            flag = "  <-- POCAS (recomendado >= 300 en train)" if split == "train" and counts[i] < 300 else ""
            print(f"         {i:>2} {n:<22} {counts[i]:>6}{flag}")


# ---------------------------------------------------------------------------
# Aumentación offline (albumentations)
# ---------------------------------------------------------------------------
def _build_albu():
    import albumentations as A
    try:  # albumentations >= 1.4
        dropout = A.CoarseDropout(num_holes_range=(2, 6), hole_height_range=(0.03, 0.09),
                                  hole_width_range=(0.03, 0.09), p=0.5)
    except TypeError:  # versiones anteriores
        dropout = A.CoarseDropout(max_holes=6, max_height=0.09, max_width=0.09,
                                  min_holes=2, min_height=0.03, min_width=0.03, p=0.5)
    return A.Compose([
        A.OneOf([A.MotionBlur(blur_limit=(5, 15)), A.GaussianBlur(blur_limit=(3, 7))], p=0.6),  # movimiento
        A.OneOf([A.RandomBrightnessContrast(0.35, 0.35), A.RandomGamma((60, 150)), A.CLAHE()], p=0.8),
        A.RandomShadow(p=0.3),
        A.ISONoise(p=0.3),
        A.ImageCompression(p=0.3),
        dropout,                                                                               # oclusiones
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.3))


def augment_offline(cfg: dict, copies: int = 1, seed: int = 0) -> None:
    import cv2
    random.seed(seed)
    np.random.seed(seed)
    tf = _build_albu()
    img_dir, lbl_dir = split_dirs(cfg, "train")
    imgs = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT and not p.stem.startswith("aug")]
    made = 0
    for im_path in imgs:
        lbl_path = lbl_dir / im_path.relative_to(img_dir).with_suffix(".txt")
        if not lbl_path.exists():
            continue
        rows = [r.split() for r in lbl_path.read_text().splitlines() if r.strip()]
        boxes = [np.clip([float(v) for v in r[1:5]], 1e-6, 1.0).tolist() for r in rows]
        labels = [int(r[0]) for r in rows]
        image = cv2.imread(str(im_path))
        if image is None:
            continue
        for k in range(copies):
            try:
                out = tf(image=image, bboxes=boxes, class_labels=labels)
            except Exception as exc:
                print(f"  [aviso] {im_path.name}: {exc}")
                continue
            stem = f"aug{k}_{im_path.stem}"
            cv2.imwrite(str(im_path.with_name(stem + ".jpg")), out["image"])
            lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, (x, y, w, h)
                     in zip(out["class_labels"], out["bboxes"])]
            (lbl_path.parent / f"{stem}.txt").write_text("\n".join(lines))
            made += 1
    print(f"Aumentación offline: {made} imágenes nuevas en {img_dir}")


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def train(args, data_yaml: Path) -> Path:
    from ultralytics import YOLO
    if args.p2:
        base = Path(args.model).stem                      # p. ej. yolov8s
        scale = base[-1] if base[-1] in "nsmlx" else "s"
        model = YOLO(f"yolov8{scale}-p2.yaml").load(f"yolov8{scale}.pt")
    else:
        model = YOLO(args.model)
    name = args.name or f"epp_{datetime.now():%Y%m%d_%H%M}"
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, cache=args.cache,
                project=str(RUNS_DIR), name=name, exist_ok=True, **TRAIN_HYP)
    best = Path(model.trainer.best)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, C.MODEL_PATH)
    print(f"\nMejores pesos: {best}\nCopiados a:   {C.MODEL_PATH}")
    return C.MODEL_PATH


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
def evaluate(args, data_yaml: Path, weights: Path) -> bool:
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out_name = f"eval_{args.split}_{datetime.now():%Y%m%d_%H%M}"
    val_batch = args.batch if args.batch > 0 else 8  # val no admite batch automático (-1)
    metrics = model.val(data=str(data_yaml), split=args.split, imgsz=args.imgsz, batch=val_batch,
                        conf=0.001, iou=0.6, device=args.device, plots=True,
                        project=str(RUNS_DIR), name=out_name, exist_ok=True)
    box = metrics.box
    names = metrics.names
    out_dir = Path(metrics.save_dir)
    P, R, M50, M5095 = float(box.mp), float(box.mr), float(box.map50), float(box.map)

    # --- Por clase ---
    per_class = []
    px = getattr(box, "px", None)
    f1c, pc, rc = getattr(box, "f1_curve", None), getattr(box, "p_curve", None), getattr(box, "r_curve", None)
    for j, ci in enumerate(box.ap_class_index):
        cname = names[int(ci)]
        row = dict(clase=cname, precision=float(box.p[j]), recall=float(box.r[j]), map50=float(box.ap50[j]))
        if px is not None and f1c is not None and len(f1c) > j:
            best = int(np.argmax(f1c[j]))
            row["conf_sugerida"] = round(float(px[best]), 3)
            thr = C.CONF_THRESHOLDS.get(cname)
            if thr is not None and pc is not None:
                k = int(np.argmin(np.abs(np.asarray(px) - thr)))
                row["P@conf_config"], row["R@conf_config"] = float(pc[j][k]), float(rc[j][k])
        row["cumple"] = all(row[m] >= TARGET for m in ("precision", "recall", "map50"))
        per_class.append(row)

    # --- Matriz de confusión (filas = predicción, columnas = verdad; última = fondo) ---
    cm = metrics.confusion_matrix.matrix
    labels = [names[i] for i in range(len(names))] + ["fondo"]
    cm_csv = out_dir / "matriz_confusion.csv"
    with open(cm_csv, "w", encoding="utf-8-sig") as f:
        f.write("pred\\verdad;" + ";".join(labels) + "\n")
        for i, lab in enumerate(labels):
            f.write(lab + ";" + ";".join(f"{int(v)}" for v in cm[i]) + "\n")
    confusions = []
    for i in range(len(labels)):
        for k in range(len(labels)):
            if i != k and cm[i, k] > 0:
                confusions.append((int(cm[i, k]), labels[k], labels[i]))
    confusions.sort(reverse=True)

    passed = P >= TARGET and R >= TARGET and M50 >= TARGET

    # --- Reporte ---
    print("\n" + "=" * 78)
    print(f" REPORTE DE VALIDACIÓN — split '{args.split}' — pesos: {weights}")
    print("=" * 78)
    print(f" Precision : {P:.3f} {'✔' if P >= TARGET else '✘'}   (objetivo >= {TARGET})")
    print(f" Recall    : {R:.3f} {'✔' if R >= TARGET else '✘'}")
    print(f" mAP@50    : {M50:.3f} {'✔' if M50 >= TARGET else '✘'}")
    print(f" mAP@50-95 : {M5095:.3f}")
    print("-" * 78)
    print(f" {'clase':<22}{'P':>7}{'R':>7}{'mAP50':>8}{'conf*':>8}{'P@cfg':>8}{'R@cfg':>8}  estado")
    for r in per_class:
        print(f" {r['clase']:<22}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['map50']:>8.3f}"
              f"{r.get('conf_sugerida', float('nan')):>8.3f}{r.get('P@conf_config', float('nan')):>8.3f}"
              f"{r.get('R@conf_config', float('nan')):>8.3f}  {'OK' if r['cumple'] else 'BAJO'}")
    print(" conf* = umbral que maximiza F1 (cópielo a config.CONF_THRESHOLDS)")
    print(" P/R globales de Ultralytics se reportan en el umbral de máximo F1 medio.")
    if confusions:
        print("-" * 78 + "\n Confusiones más frecuentes (verdad -> predicción):")
        for n, gt, pred in confusions[:8]:
            print(f"   {gt:<22} -> {pred:<22} {n:>5}")
    print("-" * 78)
    print(f" RESULTADO: {'APROBADO' if passed else 'NO APROBADO'}")
    if not passed:
        weak = [r["clase"] for r in per_class if not r["cumple"]]
        print(f" Clases a reforzar con más datos/etiquetado: {', '.join(weak) or '(global)'}")
    print(f" Gráficos (confusion_matrix*.png, PR_curve.png, F1_curve.png) en: {out_dir}")
    print("=" * 78)

    report = dict(fecha=datetime.now().isoformat(timespec="seconds"), pesos=str(weights), split=args.split,
                  imgsz=args.imgsz, objetivo=TARGET, precision=P, recall=R, map50=M50, map50_95=M5095,
                  aprobado=passed, por_clase=per_class,
                  confusiones=[dict(verdad=g, prediccion=p, n=n) for n, g, p in confusions[:20]],
                  matriz_confusion_csv=str(cm_csv))
    (out_dir / "reporte_metricas.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    return passed


def main():
    ap = argparse.ArgumentParser(description="Entrenamiento / validación YOLO para EPP")
    ap.add_argument("--mode", choices=("check", "augment", "train", "eval", "all"), default="all")
    ap.add_argument("--data", default=str(C.DATASET_YAML))
    ap.add_argument("--model", default="yolo11s.pt", help="Pesos base (yolo11n/s/m.pt, yolov8s.pt…)")
    ap.add_argument("--p2", action="store_true", help="Arquitectura YOLOv8-P2 para objetos diminutos")
    ap.add_argument("--weights", default=str(C.MODEL_PATH), help="Pesos a evaluar en --mode eval")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = automático según VRAM")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="disk", help="ram | disk | False")
    ap.add_argument("--split", default="test", help="split de evaluación (val/test)")
    ap.add_argument("--aug-copies", type=int, default=1)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    if args.cache == "False":
        args.cache = False

    data_yaml, cfg = resolve_dataset_yaml(Path(args.data))
    if args.split not in cfg:
        print(f"[aviso] El dataset no define '{args.split}'; se evalúa con 'val'.")
        args.split = "val"

    if args.mode in ("check", "all"):
        check_dataset(cfg)
    if args.mode == "augment":
        augment_offline(cfg, args.aug_copies)
        return
    weights = Path(args.weights)
    if args.mode in ("train", "all"):
        weights = train(args, data_yaml)
    if args.mode in ("eval", "all"):
        ok = evaluate(args, data_yaml, weights)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

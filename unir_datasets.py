"""Une varios datasets en formato YOLO (exportación "YOLOv8" de Roboflow u otra).

Ponga este archivo en la carpeta EPP_Vision y los datasets descomprimidos así:

  fuentes/propio/      data.yaml  train/  valid/  test/   (sus imágenes)
  fuentes/externo1/    data.yaml  train/ ...
  fuentes/externo2/    ...

  python unir_datasets.py --listar   # muestra las clases y crea mapa.yaml
  (revise mapa.yaml)
  python unir_datasets.py            # crea datasets/epp_unido/

Las carpetas cuyo nombre empieza con "propio" conservan train/val/test.
Las demás van solo a train. No modifica ni borra los originales.
"""
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

# Orden final de clases (igual a config.CLASS_NAMES). Si agrega la clase 11,
# póngala AL FINAL y actualice también config.py y data/epp_dataset.yaml.
CLASES = [
    "persona", "camisa_trabajo", "pantalon_jean", "guantes_corte",
    "gafas_seguridad", "guantes_soldadura", "mascara_soldadura",
    "mano_desnuda", "herramienta_corte", "herramienta_soldadura",
]
FUENTES, SALIDA, MAPA = Path("fuentes"), Path("datasets/epp_unido"), Path("mapa.yaml")
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def nombres(src):
    n = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    return [n[i] for i in sorted(n)] if isinstance(n, dict) else list(n)


def imagenes(src):
    """Devuelve (imagen, etiqueta, split) para las dos estructuras habituales."""
    for carpeta, split in SPLITS.items():
        for img_dir, lbl_dir in ((src / carpeta / "images", src / carpeta / "labels"),
                                 (src / "images" / carpeta, src / "labels" / carpeta)):
            if img_dir.is_dir():
                for im in sorted(img_dir.iterdir()):
                    if im.suffix.lower() in IMG:
                        yield im, lbl_dir / (im.stem + ".txt"), split


def filas(lbl):
    return [r.split() for r in lbl.read_text().splitlines() if r.strip()]


def caja(valores):
    """Si la etiqueta es un polígono, la convierte en caja (cx cy w h)."""
    if len(valores) == 4:
        return valores
    xs, ys = [float(v) for v in valores[0::2]], [float(v) for v in valores[1::2]]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    return [f"{v:.6f}" for v in (min(xs) + w / 2, min(ys) + h / 2, w, h)]


def listar(fuentes):
    mapa = {}
    for src in fuentes:
        nom = nombres(src)
        cuenta = Counter(int(r[0]) for _, l, _ in imagenes(src) if l.exists() for r in filas(l))
        print(f"\n[{src.name}]")
        for i, n in enumerate(nom):
            print(f"   {n:<30} {cuenta[i]:>6} objetos")
        mapa[src.name] = {n: (n if n in CLASES else None) for n in nom}
    if MAPA.exists():
        print(f"\n{MAPA} ya existe; no se sobrescribe.")
    else:
        MAPA.write_text(yaml.safe_dump(mapa, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"\nSe creó {MAPA}. Reemplace cada 'null' por una de estas clases "
              f"(o déjelo en null para descartarla):\n{', '.join(CLASES)}")


def unir(fuentes):
    if SALIDA.exists():
        sys.exit(f"{SALIDA} ya existe. Cámbiele el nombre antes de volver a unir.")
    if not MAPA.exists():
        sys.exit("Primero ejecute: python unir_datasets.py --listar")
    mapa = yaml.safe_load(MAPA.read_text(encoding="utf-8"))
    # Validar todo el mapa antes de copiar
    for src in fuentes:
        for n in nombres(src):
            destino = mapa.get(src.name, {}).get(n)
            if destino is not None and destino not in CLASES:
                sys.exit(f"mapa.yaml: '{destino}' ({src.name}) no está en CLASES")
    total = {s: Counter() for s in ("train", "val", "test")}
    n_img = Counter()
    for src in fuentes:
        nom = nombres(src)
        for im, lbl, split in imagenes(src):
            if not lbl.exists():
                continue
            originales = filas(lbl)
            nuevas = []
            for r in originales:
                destino = mapa.get(src.name, {}).get(nom[int(r[0])])
                if destino is not None:
                    nuevas.append([str(CLASES.index(destino))] + caja(r[1:]))
            if originales and not nuevas:
                continue  # la imagen no tiene ninguna clase útil
            if not src.name.lower().startswith("propio"):
                split = "train"
            # nombre corto: Windows falla con rutas de más de 260 caracteres
            base = f"{src.name}_{sum(n_img.values()):06d}"
            (SALIDA / "images" / split).mkdir(parents=True, exist_ok=True)
            (SALIDA / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(im, SALIDA / "images" / split / (base + im.suffix.lower()))
            (SALIDA / "labels" / split / (base + ".txt")).write_text(
                "".join(" ".join(r) + "\n" for r in nuevas))
            total[split].update(int(r[0]) for r in nuevas)
            n_img[split] += 1
    print(f"Imágenes: {dict(n_img)}\n\n{'clase':<24}{'train':>7}{'val':>6}{'test':>6}")
    for i, n in enumerate(CLASES):
        aviso = "   <-- SIN DATOS" if total["train"][i] == 0 else ""
        print(f"{n:<24}{total['train'][i]:>7}{total['val'][i]:>6}{total['test'][i]:>6}{aviso}")
    if not n_img["val"]:
        print("\nAVISO: no hay imágenes de validación; separe algunas propias en fuentes/propio/valid.")


if __name__ == "__main__":
    carpetas = sorted(p for p in FUENTES.glob("*") if (p / "data.yaml").exists())
    if not carpetas:
        sys.exit("No encontré fuentes/<nombre>/data.yaml")
    (listar if "--listar" in sys.argv else unir)(carpetas)

"""Etapa 1 · Carga de datos: localiza el dataset y construye la lista de muestras (ruta, etiqueta)."""

import os
import sys
import zipfile
from pathlib import Path

from src.config import DATA_DIR

EN_COLAB = "google.colab" in sys.modules


AVAILABLE_BREEDS = {
    # gatos
    "abyssinian", "bengal", "birman", "bombay", "british_shorthair", "egyptian_mau",
    "maine_coon", "persian", "ragdoll", "russian_blue", "siamese", "sphynx",
    # perros
    "american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle", "boxer",
    "chihuahua", "english_cocker_spaniel", "english_setter", "german_shorthaired",
    "great_pyrenees", "havanese", "japanese_chin", "keeshond", "leonberger",
    "miniature_pinscher", "newfoundland", "pomeranian", "pug", "saint_bernard", "samoyed",
    "scottish_terrier", "shiba_inu", "staffordshire_bull_terrier", "wheaten_terrier",
    "yorkshire_terrier",
}


def extraer_zip_seguro(ruta_zip, destino):
    """Extrae el ZIP en 'destino' comprobando que ningún archivo quede fuera de esa carpeta."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ruta_zip) as z:
        if any(not (destino / x.filename).resolve().is_relative_to(destino.resolve()) for x in z.infolist()):
            raise ValueError("Ruta no segura en ZIP")
        z.extractall(destino)


def buscar_carpeta_images(base):
    """Busca (recursivamente) una carpeta 'images' que contenga fotos. Devuelve su ruta o None."""
    for p in sorted(Path(base).rglob("images")):
        if p.is_dir() and any(f.suffix.lower() in (".jpg", ".jpeg", ".png") for f in p.iterdir()):
            return p
    return None


def buscar_zip(ruta_zip=None):
    """Devuelve la ruta del ZIP del dataset, o None si no hay ninguno.

    - Si se indica ruta_zip, se usa tal cual.
    - Si no, se busca SOLO en data/ (no en la raíz del proyecto ni en la carpeta actual,
      para no confundirlo con otros ZIP como el del propio proyecto).
    - Si hay varios ZIP en data/, se descartan los que parecen del proyecto (nombre con 'proyecto');
      si aun así quedan varios, se informa cuáles son.
    """
    if ruta_zip:
        return Path(ruta_zip)
    zips = sorted(Path(DATA_DIR).glob("*.zip"))
    if len(zips) > 1:
        zips = [z for z in zips if "proyecto" not in z.name.lower()]
    if len(zips) > 1:
        nombres = ", ".join(z.name for z in zips)
        raise ValueError(f"Hay varios ZIP en data/ ({nombres}). Deje solo el del dataset o indique ruta_zip.")
    return zips[0] if zips else None


def preparar_carpeta_imagenes(ruta_zip=None):
    """Devuelve la carpeta 'images' del dataset. Si aún no está descomprimido, extrae el ZIP (o lo pide en Colab).

    ruta_zip: ruta explícita al ZIP del dataset (opcional).
    """
    if buscar_carpeta_images(DATA_DIR) is None:
        ruta_zip = buscar_zip(ruta_zip)
        if ruta_zip is None and EN_COLAB:                  # último recurso: subir el ZIP con el botón de Colab (lento)
            from google.colab import files
            subidos = files.upload()
            zips = [n for n in subidos if n.endswith(".zip")]
            if len(zips) != 1:
                raise ValueError("Seleccione un único ZIP del dataset Oxford-IIIT Pet.")
            ruta_zip = Path(zips[0])
        if ruta_zip is None:
            raise ValueError(f"Copie un único ZIP del dataset Oxford-IIIT Pet en '{DATA_DIR}' (o la carpeta 'images').")
        print(f"Descomprimiendo '{ruta_zip}' en '{DATA_DIR}' ...")
        extraer_zip_seguro(ruta_zip, DATA_DIR)
    images_dir = buscar_carpeta_images(DATA_DIR)
    if images_dir is None:
        raise ValueError(f"No se encontró una carpeta 'images' con fotos dentro de '{DATA_DIR}'.")
    return images_dir


def raza_desde_archivo(fname):
    """Obtiene la raza a partir del nombre del archivo: 'Siamese_12.jpg' -> 'siamese'."""
    return os.path.splitext(fname)[0].rsplit("_", 1)[0].lower()


def listar_muestras(images_dir, breeds):
    """Devuelve (samples, breed2label): la lista de (ruta, etiqueta) de las razas pedidas y el mapeo raza -> etiqueta."""
    invalidas = [b for b in breeds if b not in AVAILABLE_BREEDS]
    assert not invalidas, f"Razas no válidas: {invalidas}. Revise la ortografía (minúsculas y guion bajo)."
    assert len(set(breeds)) == len(breeds), "Hay razas repetidas."
    breed2label = {b: i for i, b in enumerate(breeds)}
    samples = []
    for fname in sorted(os.listdir(images_dir)):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            raza = raza_desde_archivo(fname)
            if raza in breed2label:
                samples.append((os.path.join(images_dir, fname), breed2label[raza]))
    for b, lab in breed2label.items():
        assert any(l == lab for _, l in samples), f"No se encontraron imágenes de '{b}'."
    return samples, breed2label

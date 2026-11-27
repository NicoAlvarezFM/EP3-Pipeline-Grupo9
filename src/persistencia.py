"""Cierre · Guardado del modelo (.keras + .json de preprocesamiento) y predicción sobre una imagen nueva."""

import json

import numpy as np

from src.config import BREEDS, IMG_SIZE, MODELOS_CONFIG, MODELS_DIR, SEED
from src.preprocesamiento import cargar_imagen


def guardar_modelo(resultado, mean, std, arquitectura=None, sufijo="", hiperparametros=None):
    """Guarda el modelo (.keras) y su preprocesamiento (.json). Devuelve las dos rutas.

    Para el modelo optimizado (etapa 9) se pasa su `arquitectura`, un `sufijo` (p. ej. "_optimizada", para no
    pisar los archivos del modelo base) y sus `hiperparametros` (learning_rate, batch_size).
    """
    tipo = resultado["tipo"]
    arquitectura = arquitectura if arquitectura is not None else MODELOS_CONFIG[tipo]["arquitectura"]
    ruta_modelo = MODELS_DIR / f"{tipo}_mascotas{sufijo}.keras"
    ruta_prep = MODELS_DIR / f"preprocesamiento_{tipo}_mascotas{sufijo}.json"
    resultado["modelo"].save(str(ruta_modelo))
    prep = {"breeds": BREEDS, "img_size": IMG_SIZE, "interpolation": "bilinear", "mean": mean, "std": std,
            "aplanar": tipo == "mlp", "seed": SEED, "modelo": resultado["nombre"],
            "arquitectura": {k: list(v) if isinstance(v, tuple) else v for k, v in arquitectura.items()},
            "mejor_epoca": resultado["mejor_epoca"]}
    if hiperparametros:
        prep["hiperparametros"] = hiperparametros
    with open(ruta_prep, "w", encoding="utf-8") as f:
        json.dump(prep, f, ensure_ascii=False, indent=2)
    return ruta_modelo, ruta_prep


def predecir_raza(ruta_imagen, modelo, prep):
    """Devuelve (raza, probabilidad) para una imagen, con el mismo preprocesamiento del entrenamiento."""
    x = (cargar_imagen(ruta_imagen, prep["img_size"]) - prep["mean"]) / prep["std"]
    x = (x.reshape(1, -1) if prep["aplanar"] else x[np.newaxis]).astype("float32")
    probs = modelo.predict(x, verbose=0)[0]
    k = int(np.argmax(probs))
    return prep["breeds"][k], float(probs[k])

"""Etapa 3 · Preprocesamiento: carga y redimensionado, partición estratificada y estandarización sin fuga de información."""

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.config import CONFIG, IMG_SIZE, SEED


def cargar_imagen(ruta, img_size=IMG_SIZE):
    """Carga una imagen con Keras: RGB, img_size x img_size (interpolación bilineal), valores en [0, 1]."""
    img = tf.keras.utils.load_img(ruta, target_size=(img_size, img_size), interpolation="bilinear")
    return tf.keras.utils.img_to_array(img) / 255.0


def cargar_imagenes(samples, img_size=IMG_SIZE):
    """Carga todas las muestras en memoria. Devuelve X (n, alto, ancho, 3) en float32 e y (n,) en int64."""
    X = np.stack([cargar_imagen(ruta, img_size) for ruta, _ in samples]).astype("float32")
    y = np.array([lab for _, lab in samples], dtype="int64")
    return X, y


def dividir_dataset(y, seed=SEED, test_size_inicial=CONFIG["test_size_inicial"], test_size_final=CONFIG["test_size_final"]):
    """División estratificada en train / val / test (70 / 15 / 15). Devuelve un diccionario de índices."""
    idx_all = np.arange(len(y))
    idx_train, idx_temp = train_test_split(idx_all, test_size=test_size_inicial, random_state=seed, stratify=y)
    idx_val, idx_test = train_test_split(idx_temp, test_size=test_size_final, random_state=seed, stratify=y[idx_temp])
    assert not (set(idx_train) & set(idx_val)) and not (set(idx_train) & set(idx_test)) and not (set(idx_val) & set(idx_test)), \
        "Hay solapamiento entre conjuntos."
    return {"train": idx_train, "val": idx_val, "test": idx_test}


def calcular_estadisticas(X, idx_train):
    """Media y desviación de los píxeles calculadas SOLO con el conjunto de entrenamiento."""
    return float(X[idx_train].mean()), float(X[idx_train].std())


def preparar_entradas(X, indices, mean, std, aplanar):
    """Estandariza las imágenes indicadas. aplanar=True -> vectores para el MLP; False -> tensores para la CNN."""
    Xs = (X[indices] - mean) / std
    if aplanar:
        Xs = Xs.reshape(len(indices), -1)
    return Xs.astype("float32")

"""Etapa 5 · Entrenamiento: protocolo común para MLP y CNN (callbacks, historia, tiempo y mejor época)."""

import time

import numpy as np
import tensorflow as tf

from src.config import CONFIG, MODELOS_CONFIG, SEED
from src.modelos import construir_modelo


def crear_callbacks(reducelr=False, es_patience=CONFIG["es_patience"], rlrop=CONFIG["rlrop"]):
    """Early Stopping (siempre) y ReduceLROnPlateau (opcional), ambos monitoreando val_loss."""
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=es_patience, restore_best_weights=True)]
    if reducelr:
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", **rlrop))
    return callbacks


def entrenar_modelo(tipo, datos, etiquetas, seed=SEED, arquitectura=None, reducelr=None,
                    learning_rate=CONFIG["learning_rate"], batch_size=CONFIG["batch_size"],
                    epochs=CONFIG["epochs"], verbose=0):
    """Construye y entrena el modelo 'mlp' o 'cnn' con el protocolo común (train + validación, sin test).

    Los argumentos opcionales permiten cambiar un hiperparámetro a la vez (etapa 9) sin duplicar código.
    Devuelve un diccionario con: tipo, nombre, modelo, historia, segundos, epocas y mejor_epoca.
    """
    if reducelr is None:
        reducelr = MODELOS_CONFIG[tipo]["reducelr"]
    modelo = construir_modelo(tipo, datos, seed, arquitectura, learning_rate)
    t0 = time.time()
    historia = modelo.fit(datos[tipo]["train"], etiquetas["train"],
                          validation_data=(datos[tipo]["val"], etiquetas["val"]),
                          epochs=epochs, batch_size=batch_size,
                          callbacks=crear_callbacks(reducelr), verbose=verbose).history
    segundos = time.time() - t0
    b = int(np.argmin(historia["val_loss"]))
    resultado = dict(tipo=tipo, nombre=MODELOS_CONFIG[tipo]["nombre"], modelo=modelo, historia=historia,
                     segundos=segundos, epocas=len(historia["val_loss"]), mejor_epoca=b + 1)
    print(f"{resultado['nombre']:11s} | mejor época {b + 1} de {resultado['epocas']} | "
          f"val_loss {historia['val_loss'][b]:.4f} | val_accuracy {historia['val_accuracy'][b]:.4f} | "
          f"train_accuracy {historia['accuracy'][b]:.4f} | {segundos:.0f} s")
    return resultado

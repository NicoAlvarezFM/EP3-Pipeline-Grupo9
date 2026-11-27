"""Utilidades transversales: guardado de figuras y reproducibilidad."""

import matplotlib.pyplot as plt
import tensorflow as tf

from src.config import FIGURES_DIR, SEED


def save_fig(nombre):
    """Guarda la figura activa en la carpeta images/ del proyecto."""
    plt.savefig(FIGURES_DIR / nombre, dpi=150, bbox_inches="tight")


def fijar_semilla(seed=SEED):
    """Reinicia el estado global de Keras y fija las semillas de Python, NumPy y TensorFlow.

    Se llama antes de construir cada modelo, para que sus pesos iniciales, el orden de los lotes,
    el Dropout y el aumento de datos no dependan de lo que se ejecutó antes.
    """
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

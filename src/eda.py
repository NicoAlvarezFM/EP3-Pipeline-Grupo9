"""Etapa 2 · Análisis exploratorio de datos (EDA): balance de clases, ejemplos y tamaños de imagen."""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from src.config import SEED
from src.utils import save_fig


def graficar_distribucion_clases(samples, breeds, archivo="eda_distribucion_clases.png"):
    """Gráfico de barras con la cantidad de imágenes por raza. Devuelve el conteo como diccionario."""
    conteo = {b: sum(1 for _, l in samples if l == i) for i, b in enumerate(breeds)}
    plt.figure(figsize=(6, 4))
    plt.bar(conteo.keys(), conteo.values(), color="#4C72B0")
    for i, n in enumerate(conteo.values()):
        plt.text(i, n + 3, str(n), ha="center")
    plt.title("Distribución de imágenes por clase"); plt.xlabel("Raza"); plt.ylabel("Cantidad de imágenes")
    plt.xticks(rotation=20); plt.tight_layout(); save_fig(archivo); plt.show()
    return conteo


def mostrar_ejemplos_por_raza(samples, breeds, n_por_raza=6, seed=SEED, archivo="eda_ejemplos_por_raza.png"):
    """Grilla con n_por_raza imágenes originales de cada raza, elegidas al azar de forma reproducible."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(breeds), n_por_raza, figsize=(2.6 * n_por_raza, 2.9 * len(breeds)))
    for r, raza in enumerate(breeds):
        rutas = [p for p, l in samples if l == r]
        for c, k in enumerate(rng.choice(len(rutas), size=n_por_raza, replace=False)):
            axes[r, c].imshow(tf.keras.utils.load_img(rutas[k]))
            axes[r, c].set_title(raza, fontsize=10); axes[r, c].axis("off")
    plt.suptitle("Ejemplos de cada raza (originales, sin redimensionar)", y=1.0)
    plt.tight_layout(); save_fig(archivo); plt.show()


def analizar_tamanos(samples, archivo="eda_tamanos_proporciones.png"):
    """Histogramas de ancho, alto y relación de aspecto originales. Devuelve una tabla resumen."""
    anchos, altos, modos = [], [], []
    for ruta, _ in samples:
        with Image.open(ruta) as im:
            anchos.append(im.size[0]); altos.append(im.size[1]); modos.append(im.mode)
    anchos, altos = np.array(anchos), np.array(altos)
    aspecto = anchos / altos

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, v, color, titulo in [(axes[0], anchos, "#4C72B0", "Ancho original (px)"),
                                 (axes[1], altos, "#55A868", "Alto original (px)"),
                                 (axes[2], aspecto, "#C44E52", "Relación de aspecto (ancho / alto)")]:
        ax.hist(v, bins=30, color=color, edgecolor="white")
        ax.set(title=titulo, ylabel="Cantidad de imágenes")
    axes[2].axvline(1.0, color="black", linestyle="--", label="cuadrada (1:1)"); axes[2].legend()
    plt.tight_layout(); save_fig(archivo); plt.show()

    print(f"Imágenes con proporción distinta de 1:1 en más de un 10 %: {np.mean(np.abs(aspecto - 1) > 0.10):.1%}")
    print("Modos de color en los archivos originales:", dict(Counter(modos)))
    return pd.DataFrame({"Ancho (px)": anchos, "Alto (px)": altos, "Aspecto": aspecto}).describe().loc[
        ["min", "50%", "max"]].rename(index={"50%": "mediana"}).round(2)

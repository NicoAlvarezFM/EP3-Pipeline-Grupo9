"""Etapa 6 · Regularización: curvas de aprendizaje y medidas de generalización de cada modelo."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import save_fig


def graficar_curvas(resultado, archivo=None):
    """Curvas por época: pérdida, accuracy, F1 macro (train y val) y precision/recall (val), con la mejor época marcada."""
    h, nombre = resultado["historia"], resultado["nombre"]
    ep = range(1, len(h["loss"]) + 1)
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.5))
    axes[0].plot(ep, h["loss"], "o-", ms=3, label="Train"); axes[0].plot(ep, h["val_loss"], "s-", ms=3, label="Validación")
    axes[0].set(title="Pérdida", ylabel="Pérdida"); axes[0].set_ylim(0, max(max(h["loss"]), max(h["val_loss"])) * 1.05)
    axes[1].plot(ep, h["accuracy"], "o-", ms=3, label="Train"); axes[1].plot(ep, h["val_accuracy"], "s-", ms=3, label="Validación")
    axes[1].set(title="Accuracy", ylabel="Accuracy")
    axes[2].plot(ep, h["f1"], "r--", alpha=0.5, label="F1 (train)"); axes[2].plot(ep, h["val_f1"], "r-s", ms=3, label="F1 (val)")
    axes[2].set(title="F1 macro", ylabel="F1")
    axes[3].plot(ep, h["val_precision"], "g-s", ms=3, label="Precision (val)"); axes[3].plot(ep, h["val_recall"], "b-s", ms=3, label="Recall (val)")
    axes[3].set(title="Precision y recall macro (validación)", ylabel="Valor")
    for i, ax in enumerate(axes):
        ax.axvline(resultado["mejor_epoca"], color="gray", ls="--", lw=1)
        ax.set_xlabel("Época"); ax.grid(alpha=0.3); ax.legend()
        if i > 0:
            ax.set_ylim(0, 1)
    fig.suptitle(f"{nombre}: curvas de aprendizaje (línea gris = mejor época, pesos restaurados)", y=1.02)
    plt.tight_layout()
    if archivo:
        save_fig(archivo)
    plt.show()


def inestabilidad(historia, desde=10):
    """Salto promedio |val_loss[t] - val_loss[t-1]| desde la época 'desde'. Menor = validación más estable."""
    v = np.array(historia["val_loss"])[desde - 1:]
    return float(np.mean(np.abs(np.diff(v)))) if len(v) > 1 else float("nan")


def tabla_generalizacion(resultados):
    """Resumen de la generalización de cada modelo en su mejor época."""
    filas = []
    for r in resultados.values():
        h, b = r["historia"], r["mejor_epoca"] - 1
        primer_cruce = next((e + 1 for e in range(r["epocas"]) if h["loss"][e] < h["val_loss"][e]), None)
        filas.append({"Modelo": r["nombre"], "Épocas ejecutadas": r["epocas"], "Mejor época": r["mejor_epoca"],
                      "Pérdida train": h["loss"][b], "Pérdida val": h["val_loss"][b],
                      "Accuracy train": h["accuracy"][b], "Accuracy val": h["val_accuracy"][b],
                      "Brecha accuracy (train − val)": h["accuracy"][b] - h["val_accuracy"][b],
                      "Inestabilidad val_loss": inestabilidad(h),
                      "1ª época con pérdida train < val": primer_cruce})
    return pd.DataFrame(filas).set_index("Modelo")


def graficar_validacion_comparada(resultados, archivo="comparacion_curvas_validacion.png"):
    """Pérdida y accuracy de validación de todos los modelos en un mismo gráfico."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for r, color in zip(resultados.values(), ["#8172B2", "#55A868", "#C44E52", "#4C72B0"]):
        ep = range(1, r["epocas"] + 1)
        axes[0].plot(ep, r["historia"]["val_loss"], color=color, label=r["nombre"])
        axes[1].plot(ep, r["historia"]["val_accuracy"], color=color, label=r["nombre"])
    axes[0].set(title="Pérdida de validación", xlabel="Época", ylabel="Pérdida")
    axes[1].set(title="Accuracy de validación", xlabel="Época", ylabel="Accuracy"); axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); save_fig(archivo); plt.show()

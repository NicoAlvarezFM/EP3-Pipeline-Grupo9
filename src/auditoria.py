"""Etapa 8 · Auditoría: análisis de errores, confianza y calibración, Grad-CAM y mapas de características."""

import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import BREEDS
from src.utils import save_fig


ESPECIE = {"samoyed": "perro", "bombay": "gato", "siamese": "gato", "yorkshire_terrier": "perro"}


def indices_errores(ev, y_true):
    """Índices de test mal clasificados, en orden fijo (clase real -> clase predicha -> posición)."""
    return sorted([k for k in range(len(y_true)) if ev["y_pred"][k] != y_true[k]],
                  key=lambda k: (y_true[k], ev["y_pred"][k], k))


def mostrar_errores(ev, y_true, samples, idx_test, otra_ev=None, ncols=6, archivo=None):
    """Grilla con todas las imágenes mal clasificadas (numeradas) y tabla con el detalle de cada error."""
    errores = indices_errores(ev, y_true)
    if not errores:
        print(f"{ev['nombre']}: sin errores en test.")
        return pd.DataFrame()
    nrows = int(np.ceil(len(errores) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for n, (ax, k) in enumerate(zip(axes, errores), start=1):
        ax.imshow(tf.keras.utils.load_img(samples[idx_test[k]][0]))
        ax.set_title(f"#{n}  Real: {BREEDS[y_true[k]]}\nPred: {BREEDS[ev['y_pred'][k]]} ({ev['y_prob'][k, ev['y_pred'][k]]:.0%})",
                     fontsize=8, color="red")
    fig.suptitle(f"{ev['nombre']}: imágenes mal clasificadas en test ({len(errores)} de {len(y_true)})", y=1.0)
    plt.tight_layout()
    if archivo:
        save_fig(archivo)
    plt.show()
    filas = []
    for n, k in enumerate(errores, start=1):
        fila = {"#": n, "Archivo": os.path.basename(samples[idx_test[k]][0]), "Real": BREEDS[y_true[k]],
                "Predicho": BREEDS[ev["y_pred"][k]], "Confianza": round(float(ev["y_prob"][k, ev["y_pred"][k]]), 3),
                "Entre especies": ESPECIE[BREEDS[y_true[k]]] != ESPECIE[BREEDS[ev["y_pred"][k]]]}
        if otra_ev is not None:
            fila[f"Predicho {otra_ev['nombre']}"] = BREEDS[otra_ev["y_pred"][k]]
        filas.append(fila)
    return pd.DataFrame(filas).set_index("#")


def calibracion(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (ECE) y tabla por intervalos de confianza (confianza = probabilidad máxima)."""
    conf, acierto = y_prob.max(axis=1), (y_prob.argmax(axis=1) == y_true)
    bordes = np.linspace(0, 1, n_bins + 1)
    filas, ece = [], 0.0
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acierto[m].mean() - conf[m].mean())
            filas.append({"Intervalo": f"({lo:.1f}, {hi:.1f}]", "Imágenes": int(m.sum()),
                          "Confianza media": conf[m].mean(), "Accuracy": acierto[m].mean()})
    return float(ece), pd.DataFrame(filas).set_index("Intervalo")


def analizar_confianza(evaluaciones, y_true, archivo="confianza_aciertos_errores.png"):
    """Histogramas de confianza en aciertos y errores, diagrama de calibración y tabla resumen por modelo."""
    fig, axes = plt.subplots(1, len(evaluaciones) + 1, figsize=(6 * (len(evaluaciones) + 1), 4.2))
    resumen = []
    for ax, ev, color in zip(axes, evaluaciones.values(), ["#8172B2", "#55A868"]):
        conf = ev["y_prob"].max(axis=1)
        ok = ev["y_pred"] == y_true
        ax.hist(conf[ok], bins=np.linspace(0.25, 1, 16), alpha=0.55, color="green", label=f"Aciertos ({ok.sum()})")
        ax.hist(conf[~ok], bins=np.linspace(0.25, 1, 16), alpha=0.55, color="red", label=f"Errores ({(~ok).sum()})")
        ax.set(title=f"{ev['nombre']}: confianza de la predicción", xlabel="Probabilidad de la clase predicha", ylabel="Imágenes")
        ax.legend(); ax.grid(alpha=0.3)
        ece, tabla = calibracion(y_true, ev["y_prob"])
        axes[-1].plot(tabla["Confianza media"], tabla["Accuracy"], "o-", color=color, label=f"{ev['nombre']} (ECE = {ece:.3f})")
        resumen.append({"Modelo": ev["nombre"], "Confianza mediana (aciertos)": np.median(conf[ok]),
                        "Confianza mediana (errores)": np.median(conf[~ok]) if (~ok).any() else np.nan,
                        "Errores con confianza ≥ 90 %": int(np.sum(~ok & (conf >= 0.9))),
                        "Total de errores": int((~ok).sum()), "ECE": ece})
    axes[-1].plot([0, 1], [0, 1], "k--", lw=1, label="Calibración perfecta")
    axes[-1].set(title="Diagrama de calibración", xlabel="Confianza media del intervalo", ylabel="Accuracy del intervalo",
                 xlim=(0, 1), ylim=(0, 1))
    axes[-1].legend(fontsize=8); axes[-1].grid(alpha=0.3)
    plt.tight_layout(); save_fig(archivo); plt.show()
    return pd.DataFrame(resumen).set_index("Modelo")


def resumen_errores(evaluaciones, y_true):
    """Cantidad de errores, cuántos cruzan especies (gato <-> perro) y pares más confundidos de cada modelo."""
    filas = []
    for ev in evaluaciones.values():
        err = [k for k in range(len(y_true)) if ev["y_pred"][k] != y_true[k]]
        entre = sum(ESPECIE[BREEDS[y_true[k]]] != ESPECIE[BREEDS[ev["y_pred"][k]]] for k in err)
        pares = Counter(f"{BREEDS[y_true[k]]} → {BREEDS[ev['y_pred'][k]]}" for k in err).most_common(3)
        filas.append({"Modelo": ev["nombre"], "Errores": len(err),
                      "Entre especies": f"{entre} ({entre / len(err):.0%})" if err else "0",
                      "Pares más confundidos": "; ".join(f"{p} ({n})" for p, n in pares)})
    return pd.DataFrame(filas).set_index("Modelo")


def grilla_diferencias(indices, titulo, archivo, color, ev_mlp, ev_cnn, y_true, samples, idx_test, maximo=12, ncols=6):
    """Grilla de imágenes de test con la predicción de ambos modelos."""
    if not indices:
        print(f"{titulo}: ninguna imagen.")
        return
    mostrar = indices[:maximo]
    nrows = int(np.ceil(len(mostrar) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, k in zip(axes, mostrar):
        ax.imshow(tf.keras.utils.load_img(samples[idx_test[k]][0]))
        ax.set_title(f"Real: {BREEDS[y_true[k]]}\nMLP: {BREEDS[ev_mlp['y_pred'][k]]} | CNN: {BREEDS[ev_cnn['y_pred'][k]]}",
                     fontsize=8, color=color)
    extra = f" (se muestran {len(mostrar)} de {len(indices)})" if len(indices) > maximo else f" ({len(indices)})"
    fig.suptitle(titulo + extra, y=1.0)
    plt.tight_layout(); save_fig(archivo); plt.show()


def crear_gradcam(modelo, capa_conv="act_4", capa_previa="dropout_2", capa_salida="salida"):
    """Devuelve una función gradcam(x, clase) -> mapa en [0, 1] para un modelo CNN funcional."""
    grad_model = tf.keras.Model(modelo.input, [modelo.get_layer(capa_conv).output, modelo.get_layer(capa_previa).output])
    W, b = [tf.constant(w) for w in modelo.get_layer(capa_salida).get_weights()]

    def gradcam(x, clase):
        x = tf.convert_to_tensor(x)
        with tf.GradientTape() as tape:
            mapas, h = grad_model(x, training=False)          # sin Dropout ni aumento de datos
            score = (tf.matmul(h, W) + b)[:, clase]             # logit de la raza (antes de la softmax)
        grads = tape.gradient(score, mapas)
        pesos = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(pesos * mapas, axis=-1))[0].numpy()
        return cam / cam.max() if cam.max() > 0 else cam

    return gradcam


def mostrar_gradcam(indices, ev, gradcam, X_test, y_true, samples, idx_test, titulo, archivo=None):
    """Por cada imagen de test: original | Grad-CAM de la raza predicha | Grad-CAM de la raza real."""
    if len(indices) == 0:
        print(f"{titulo}: ninguna imagen.")
        return
    fig, axes = plt.subplots(len(indices), 3, figsize=(10, 3.2 * len(indices)))
    axes = np.atleast_2d(axes)
    for fila, k in zip(axes, indices):
        img = tf.keras.utils.load_img(samples[idx_test[k]][0])
        real, pred = int(y_true[k]), int(ev["y_pred"][k])
        fila[0].imshow(img)
        fila[0].set_title(f"Real: {BREEDS[real]}\nPred: {BREEDS[pred]} ({ev['y_prob'][k, pred]:.0%})", fontsize=8,
                          color="green" if real == pred else "red")
        for ax, clase, etiqueta in [(fila[1], pred, "predicha"), (fila[2], real, "real")]:
            cam = gradcam(X_test[k:k + 1], clase)
            cam_r = tf.image.resize(cam[..., None], (img.size[1], img.size[0]), method="bilinear").numpy()[..., 0]
            ax.imshow(img); ax.imshow(cam_r, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.set_title(f"Grad-CAM raza {etiqueta}:\n{BREEDS[clase]}", fontsize=8)
        for ax in fila:
            ax.axis("off")
    fig.suptitle(titulo, y=1.0)
    plt.tight_layout()
    if archivo:
        save_fig(archivo)
    plt.show()


def mostrar_feature_maps(modelo, k, ev, X_test, y_true, X_originales, idx_test, n_maps=8, titulo="", archivo=None):
    """Imagen de test k y los n_maps mapas más activos de cada bloque convolucional (capas act_i)."""
    nombres = [l.name for l in modelo.layers if l.name.startswith("act_")]
    extractor = tf.keras.Model(modelo.input, [modelo.get_layer(n).output for n in nombres])
    activaciones = extractor.predict(X_test[k:k + 1], verbose=0)
    fig, axes = plt.subplots(len(activaciones) + 1, n_maps, figsize=(1.9 * n_maps, 2.0 * (len(activaciones) + 1)))
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0, 0].imshow(X_originales[idx_test[k]]); axes[0, 0].set_ylabel("Entrada", fontsize=9)
    axes[0, 1].text(0.0, 0.5, f"Real: {BREEDS[y_true[k]]}\nPred.: {BREEDS[ev['y_pred'][k]]} ({ev['y_prob'][k, ev['y_pred'][k]]:.0%})",
                    fontsize=10, va="center", transform=axes[0, 1].transAxes)
    for c in range(2, n_maps):
        axes[0, c].axis("off")
    for r, act in enumerate(activaciones, start=1):
        mapa = act[0]
        for c, f in enumerate(np.argsort(mapa.mean(axis=(0, 1)))[::-1][:n_maps]):
            m_ = mapa[:, :, f]
            rango = m_.max() - m_.min()
            axes[r, c].imshow((m_ - m_.min()) / rango if rango > 0 else m_, cmap="viridis")
            axes[r, c].set_title(f"f{f}", fontsize=7)
        axes[r, 0].set_ylabel(f"Bloque {r}\n{mapa.shape[0]}×{mapa.shape[1]}", fontsize=9)
    fig.suptitle(titulo, y=1.0)
    plt.tight_layout()
    if archivo:
        save_fig(archivo)
    plt.show()

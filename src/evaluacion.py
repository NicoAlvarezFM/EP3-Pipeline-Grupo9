"""Etapa 7 · Evaluación: métricas en test, ROC-AUC, matrices de confusión, comparación MLP vs CNN, McNemar y KPIs."""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import label_binarize

from src.config import BREEDS, CONFIG, NUM_CLASSES
from src.utils import save_fig


def evaluar_modelo(resultado, datos, etiquetas, n_rep=5):
    """Evalúa un modelo entrenado en test. Devuelve un diccionario con métricas, probabilidades y predicciones."""
    tipo, modelo = resultado["tipo"], resultado["modelo"]
    X_test, y_test = datos[tipo]["test"], etiquetas["test"]
    test_loss, test_acc = modelo.evaluate(X_test, y_test, verbose=0)[:2]

    modelo.predict(X_test, verbose=0)                       # calentamiento (la primera llamada construye el grafo)
    tiempos = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        y_prob = modelo.predict(X_test, batch_size=CONFIG["batch_size"], verbose=0)
        tiempos.append((time.perf_counter() - t0) * 1000 / len(X_test))
    y_pred = np.argmax(y_prob, axis=1)

    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    p_c, r_c, f_c, _ = precision_recall_fscore_support(y_test, y_pred, labels=range(NUM_CLASSES), zero_division=0)
    y_bin = label_binarize(y_test, classes=range(NUM_CLASSES))
    return dict(
        tipo=tipo, nombre=resultado["nombre"], loss=float(test_loss), accuracy=float(test_acc),
        precision=p, recall=r, f1=f, precision_clase=p_c, recall_clase=r_c, f1_clase=f_c,
        cm=confusion_matrix(y_test, y_pred, labels=range(NUM_CLASSES)),
        auc_clase=np.array([roc_auc_score(y_bin[:, i], y_prob[:, i]) for i in range(NUM_CLASSES)]),
        auc_macro=float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")),
        y_prob=y_prob, y_pred=y_pred, ms_por_imagen=float(np.median(tiempos)),
    )


def tabla_por_raza(ev):
    """Precision, recall, F1, ROC-AUC y conteos (VP, FN, FP) por raza de un modelo evaluado."""
    cm = ev["cm"]
    vp = cm.diagonal()
    return pd.DataFrame({"VP": vp, "FN": cm.sum(axis=1) - vp, "FP": cm.sum(axis=0) - vp,
                         "Precision": ev["precision_clase"], "Recall": ev["recall_clase"],
                         "F1": ev["f1_clase"], "ROC-AUC": ev["auc_clase"]}, index=BREEDS)


def graficar_matrices_confusion(evaluaciones, archivo="matrices_confusion.png"):
    """Matriz de confusión de cada modelo: color = % de la fila (clase real), texto = conteo y %."""
    fig, axes = plt.subplots(1, len(evaluaciones), figsize=(6.5 * len(evaluaciones), 5.2), squeeze=False)
    for ax, ev in zip(axes[0], evaluaciones.values()):
        cm = ev["cm"]
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        annot = np.array([[f"{cm[i, j]}\n({cm_norm[i, j]:.0%})" for j in range(NUM_CLASSES)] for i in range(NUM_CLASSES)])
        sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                    xticklabels=BREEDS, yticklabels=BREEDS, ax=ax)
        ax.set(title=f"{ev['nombre']} – accuracy {ev['accuracy']:.1%}", xlabel="Predicción", ylabel="Real")
    plt.tight_layout(); save_fig(archivo); plt.show()


def graficar_curvas_roc(evaluaciones, y_true, archivo="curvas_roc.png"):
    """Curvas ROC one-vs-rest por raza para cada modelo, con el AUC de cada raza y el AUC macro."""
    y_bin = label_binarize(y_true, classes=range(NUM_CLASSES))
    fig, axes = plt.subplots(1, len(evaluaciones), figsize=(6.3 * len(evaluaciones), 5.3), squeeze=False)
    for ax, ev in zip(axes[0], evaluaciones.values()):
        for i, raza in enumerate(BREEDS):
            fpr, tpr, _ = roc_curve(y_bin[:, i], ev["y_prob"][:, i])
            ax.plot(fpr, tpr, lw=2, label=f"{raza} (AUC = {ev['auc_clase'][i]:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar (AUC = 0,5)")
        ax.set(title=f"{ev['nombre']}: ROC one-vs-rest\nAUC macro = {ev['auc_macro']:.3f}",
               xlabel="Tasa de falsos positivos (1 − especificidad)", ylabel="Tasa de verdaderos positivos (recall)",
               xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
        ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); save_fig(archivo); plt.show()


def tabla_comparativa(resultados, evaluaciones):
    """Tabla MLP vs CNN: desempeño en test, tamaño, costo de entrenamiento y latencia de inferencia."""
    columnas = {}
    for tipo in resultados:
        r, ev = resultados[tipo], evaluaciones[tipo]
        columnas[r["nombre"]] = {
            "Accuracy (test)": ev["accuracy"], "Pérdida (test)": ev["loss"],
            "Precision macro": ev["precision"], "Recall macro": ev["recall"], "F1 macro": ev["f1"],
            "Recall mínimo por raza": ev["recall_clase"].min(), "ROC-AUC macro (OvR)": ev["auc_macro"],
            "Parámetros": r["modelo"].count_params(), "Épocas ejecutadas": r["epocas"], "Mejor época": r["mejor_epoca"],
            "Tiempo de entrenamiento (s)": r["segundos"], "Segundos por época": r["segundos"] / r["epocas"],
            "Inferencia (ms por imagen)": ev["ms_por_imagen"],
        }
    df = pd.DataFrame(columnas)
    df["Diferencia (CNN − MLP)"] = df.iloc[:, 1] - df.iloc[:, 0]
    enteros = ["Parámetros", "Épocas ejecutadas", "Mejor época"]
    fmt = df.astype(object)
    for fila in df.index:
        fmt.loc[fila] = [f"{v:+,.0f}" if (fila in enteros and c.startswith("Diferencia")) else
                         f"{v:,.0f}" if fila in enteros else
                         f"{v:+.4f}" if c.startswith("Diferencia") else f"{v:.4f}"
                         for c, v in df.loc[fila].items()]
    return df, fmt


def graficar_por_raza(evaluaciones, archivo="comparacion_por_raza.png"):
    """Barras de recall, F1 y ROC-AUC por raza para cada modelo."""
    xs, n = np.arange(NUM_CLASSES), len(evaluaciones)
    ancho = 0.8 / n
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.5))
    for ax, clave, titulo in zip(axes, ["recall_clase", "f1_clase", "auc_clase"], ["Recall por raza", "F1 por raza", "ROC-AUC por raza"]):
        for j, (ev, color) in enumerate(zip(evaluaciones.values(), ["#8172B2", "#55A868", "#C44E52", "#4C72B0"])):
            ax.bar(xs - 0.4 + ancho * (j + 0.5), ev[clave], ancho, label=ev["nombre"], color=color)
        if clave == "recall_clase":
            ax.axhline(CONFIG["kpi_recall_min"], color="red", ls=":", lw=1, label="Meta de recall")
        ax.set_xticks(xs); ax.set_xticklabels(BREEDS, rotation=15)
        ax.set_ylim(0, 1.05); ax.set_title(titulo); ax.grid(axis="y", alpha=0.3); ax.legend()
    plt.tight_layout(); save_fig(archivo); plt.show()


def prueba_mcnemar(y_true, pred_a, pred_b, nombre_a="MLP", nombre_b="CNN"):
    """Prueba de McNemar exacta (bilateral) sobre las mismas imágenes. Devuelve la tabla 2x2 y el valor p."""
    ok_a, ok_b = pred_a == y_true, pred_b == y_true
    tabla = pd.DataFrame([[int(np.sum(ok_a & ok_b)), int(np.sum(ok_a & ~ok_b))],
                          [int(np.sum(~ok_a & ok_b)), int(np.sum(~ok_a & ~ok_b))]],
                         index=[f"{nombre_a} acierta", f"{nombre_a} falla"],
                         columns=[f"{nombre_b} acierta", f"{nombre_b} falla"])
    solo_a, solo_b = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    p_valor = binomtest(min(solo_a, solo_b), solo_a + solo_b, 0.5).pvalue if (solo_a + solo_b) > 0 else None
    return tabla, solo_a, solo_b, p_valor


def evaluar_kpis(evaluaciones):
    """Compara cada modelo con las metas de accuracy y recall mínimo por raza."""
    filas = []
    for ev in evaluaciones.values():
        k = int(ev["recall_clase"].argmin())
        filas.append({"Modelo": ev["nombre"],
                      "Accuracy (test)": f"{ev['accuracy']:.2%}",
                      f"¿Accuracy ≥ {CONFIG['kpi_accuracy']:.0%}?": "Sí" if ev["accuracy"] >= CONFIG["kpi_accuracy"] else "No",
                      "Recall mínimo (raza)": f"{ev['recall_clase'][k]:.2f} ({BREEDS[k]})",
                      f"¿Recall mín. ≥ {CONFIG['kpi_recall_min']}?": "Sí" if ev["recall_clase"][k] >= CONFIG["kpi_recall_min"] else "No"})
    return pd.DataFrame(filas).set_index("Modelo")

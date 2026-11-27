"""Etapa 9 · Optimización de hiperparámetros con validación cruzada.

Protocolo (el mismo para la MLP y la CNN):
  1. Validación cruzada estratificada de K folds sobre train + val. El conjunto de test NO participa.
  2. Se cambia UN hiperparámetro a la vez (búsqueda en rejilla de un solo eje). Al terminar cada eje se fija el
     mejor valor y se pasa al siguiente (búsqueda "coordenada a coordenada").
  3. Cada configuración se resume como media ± desviación estándar [mínimo–máximo] entre folds.
     La desviación estándar es la muestral (ddof = 1).
  4. Criterio de selección: menor val_loss medio. Para no elegir por ruido, la configuración vigente solo se
     reemplaza si la mejora es mayor que 1 desviación estándar del mejor valor.
  5. La configuración final se reentrena con varias semillas y se evalúa en test: media ± desv. [mín–máx].
"""

import contextlib
import io
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

from src.config import BREEDS, CONFIG, MODELOS_CONFIG, NUM_CLASSES, SEED
from src.entrenamiento import entrenar_modelo
from src.evaluacion import evaluar_modelo
from src.preprocesamiento import calcular_estadisticas, preparar_entradas
from src.utils import save_fig

K_FOLDS = 5
SEMILLAS = (42, 43, 44, 45, 46)

# Un hiperparámetro a la vez, en este orden. Cada lista incluye el valor base del pipeline.
REJILLA = {
    "mlp": {
        "learning_rate": (3e-4, 1e-3, 3e-3),
        "batch_size": (16, 32, 64),
        "dropout": (0.2, 0.3, 0.4),
        "units": ((64, 32, 16), (128, 64, 32), (256, 128, 64)),
    },
    "cnn": {
        "learning_rate": (3e-4, 1e-3, 3e-3),
        "batch_size": (16, 32, 64),
        "dropout": (0.2, 0.3, 0.4),
        "unidades_densa": (32, 64, 128),
    },
}

_HP_ENTRENAMIENTO = ("learning_rate", "batch_size")   # el resto de los hiperparámetros pertenece a la arquitectura
_METRICAS_CV = ("val_loss", "val_accuracy", "val_f1", "val_recall_min", "train_accuracy", "brecha",
                "epocas", "segundos")


# ---------------------------------------------------------------- estadística descriptiva
def resumen_estadistico(valores):
    """Media, desviación estándar muestral (ddof=1), mínimo y máximo de una lista de valores."""
    v = np.asarray(valores, dtype=float)
    return dict(media=float(v.mean()), desv=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                minimo=float(v.min()), maximo=float(v.max()))


def formato_msr(valores, dec=4):
    """Texto 'media ± desv [mín–máx]' para una lista de valores."""
    r = resumen_estadistico(valores)
    return f"{r['media']:.{dec}f} ± {r['desv']:.{dec}f} [{r['minimo']:.{dec}f}–{r['maximo']:.{dec}f}]"


# ---------------------------------------------------------------- validación cruzada
def crear_folds(y, idx, k=K_FOLDS, seed=SEED):
    """K folds estratificados sobre train + val. Devuelve una lista de (índices_train, índices_val) globales.

    El test queda fuera: se comprueba que ningún índice de test aparezca en los folds.
    """
    idx_cv = np.concatenate([idx["train"], idx["val"]])
    assert not set(idx_cv) & set(idx["test"]), "El test no puede participar en la validación cruzada"
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(idx_cv[tr], idx_cv[va]) for tr, va in skf.split(idx_cv, y[idx_cv])]


def resumen_folds(y, folds):
    """Tabla con el tamaño de cada fold y cuántas imágenes de cada raza tiene su parte de validación."""
    filas = []
    for i, (tr, va) in enumerate(folds, start=1):
        fila = {"fold": i, "imágenes train": len(tr), "imágenes val": len(va)}
        fila.update({b: int(np.sum(y[va] == c)) for c, b in enumerate(BREEDS)})
        filas.append(fila)
    return pd.DataFrame(filas).set_index("fold")


def datos_del_fold(tipo, X, y, idx_tr, idx_va):
    """Arma datos y etiquetas de un fold. La media y desviación de la estandarización salen SOLO de su train."""
    mean, std = calcular_estadisticas(X, idx_tr)
    aplanar = tipo == "mlp"
    datos = {tipo: {"train": preparar_entradas(X, idx_tr, mean, std, aplanar),
                    "val": preparar_entradas(X, idx_va, mean, std, aplanar)}}
    etiquetas = {"train": y[idx_tr], "val": y[idx_va]}
    return datos, etiquetas


# ---------------------------------------------------------------- configuraciones
def config_base(tipo):
    """Configuración vigente del pipeline (arquitectura, learning rate y batch size) para 'mlp' o 'cnn'."""
    return dict(arquitectura=dict(MODELOS_CONFIG[tipo]["arquitectura"]),
                learning_rate=CONFIG["learning_rate"], batch_size=CONFIG["batch_size"])


def aplicar_cambio(config, hiperparametro, valor):
    """Copia de la configuración con UN hiperparámetro cambiado."""
    nueva = dict(config, arquitectura=dict(config["arquitectura"]))
    if hiperparametro in _HP_ENTRENAMIENTO:
        nueva[hiperparametro] = valor
    else:
        nueva["arquitectura"][hiperparametro] = valor
    return nueva


def valor_de(config, hiperparametro):
    """Valor actual de un hiperparámetro dentro de una configuración."""
    return config[hiperparametro] if hiperparametro in _HP_ENTRENAMIENTO else config["arquitectura"][hiperparametro]


def clave(config):
    """Identificador de texto de una configuración (sirve para no repetir experimentos ya hechos)."""
    return f"{sorted(config['arquitectura'].items())}|lr={config['learning_rate']}|bs={config['batch_size']}"


def describir(config):
    """Texto corto con la configuración."""
    arq = ", ".join(f"{k}={v}" for k, v in config["arquitectura"].items())
    return f"{arq}, learning_rate={config['learning_rate']}, batch_size={config['batch_size']}"


def _entrenar_silencioso(tipo, datos, etiquetas, config, seed):
    """entrenar_modelo sin imprimir su línea de resumen (en la validación cruzada serían demasiadas)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return entrenar_modelo(tipo, datos, etiquetas, seed=seed, arquitectura=config["arquitectura"],
                               learning_rate=config["learning_rate"], batch_size=config["batch_size"])


# ---------------------------------------------------------------- una configuración con CV
def validar_cv(tipo, X, y, folds, config, seed=SEED):
    """Entrena la configuración en cada fold y devuelve un diccionario {métrica: lista con un valor por fold}.

    Las métricas se toman en la mejor época del fold (Early Stopping restaura esos pesos):
    val_loss, val_accuracy, val_f1 (macro), val_recall_min (peor raza), train_accuracy,
    brecha (train_accuracy − val_accuracy), epocas y segundos.
    """
    m = {k: [] for k in _METRICAS_CV}
    for idx_tr, idx_va in folds:
        datos, etiquetas = datos_del_fold(tipo, X, y, idx_tr, idx_va)
        r = _entrenar_silencioso(tipo, datos, etiquetas, config, seed)
        h, b = r["historia"], r["mejor_epoca"] - 1
        pred = np.argmax(r["modelo"].predict(datos[tipo]["val"], verbose=0), axis=1)
        y_va = etiquetas["val"]
        m["val_loss"].append(h["val_loss"][b])
        m["val_accuracy"].append(h["val_accuracy"][b])
        m["val_f1"].append(f1_score(y_va, pred, average="macro", zero_division=0))
        m["val_recall_min"].append(recall_score(y_va, pred, labels=range(NUM_CLASSES), average=None,
                                                zero_division=0).min())
        m["train_accuracy"].append(h["accuracy"][b])
        m["brecha"].append(h["accuracy"][b] - h["val_accuracy"][b])
        m["epocas"].append(r["epocas"])
        m["segundos"].append(r["segundos"])
        tf.keras.backend.clear_session()
    return m


# ---------------------------------------------------------------- un hiperparámetro a la vez
def buscar_hiperparametro(tipo, X, y, folds, base, hiperparametro, valores, cache, seed=SEED):
    """Prueba los valores de UN hiperparámetro (el resto queda como en `base`) con validación cruzada.

    Devuelve (tabla, configuración elegida). `cache` guarda los resultados ya calculados para no repetir
    el mismo experimento (por ejemplo la configuración base, que aparece en todas las rejillas).
    """
    valores = list(valores)
    v_base = valor_de(base, hiperparametro)
    if v_base not in valores:
        valores.insert(0, v_base)

    filas = []
    for v in valores:
        cfg = aplicar_cambio(base, hiperparametro, v)
        k = clave(cfg)
        if k not in cache:
            t0 = time.time()
            cache[k] = validar_cv(tipo, X, y, folds, cfg, seed)
            r = resumen_estadistico(cache[k]["val_loss"])
            print(f"  [{tipo}] {hiperparametro} = {v}: val_loss {r['media']:.4f} ± {r['desv']:.4f} "
                  f"({time.time() - t0:.0f} s)")
        res = {met: resumen_estadistico(cache[k][met]) for met in _METRICAS_CV}
        fila = {"valor": v, "es_base": v == v_base}
        for met in ("val_loss", "val_accuracy", "val_f1", "val_recall_min"):
            fila.update({f"{met}_media": res[met]["media"], f"{met}_desv": res[met]["desv"],
                         f"{met}_min": res[met]["minimo"], f"{met}_max": res[met]["maximo"]})
        fila.update(brecha_media=res["brecha"]["media"], brecha_desv=res["brecha"]["desv"],
                    epocas_media=res["epocas"]["media"], segundos_media=res["segundos"]["media"])
        filas.append(fila)

    tabla = pd.DataFrame(filas)
    i_mejor = int(tabla["val_loss_media"].idxmin())
    i_base = int(tabla.index[tabla["es_base"]][0])
    tabla["dentro_1DE_del_mejor"] = tabla["val_loss_media"] <= tabla.loc[i_mejor, "val_loss_media"] + tabla.loc[i_mejor, "val_loss_desv"]
    # Regla anti-ruido: se cambia el valor vigente solo si la mejora supera 1 desviación estándar del mejor.
    mejora = tabla.loc[i_base, "val_loss_media"] - tabla.loc[i_mejor, "val_loss_media"]
    i_sel = i_base if mejora <= tabla.loc[i_mejor, "val_loss_desv"] else i_mejor
    tabla["seleccionado"] = False
    tabla.loc[i_sel, "seleccionado"] = True
    tabla.insert(0, "hiperparametro", hiperparametro)
    return tabla, aplicar_cambio(base, hiperparametro, valores[i_sel])   # valores[i_sel]: el valor original (no el de pandas)


def optimizar_un_hiperparametro_a_la_vez(tipo, X, y, folds, rejilla=None, base=None, seed=SEED):
    """Recorre la rejilla eje por eje, fijando el mejor valor de cada hiperparámetro antes de pasar al siguiente.

    Devuelve (configuración final, {hiperparámetro: tabla}, cache). En `cache` está la validación cruzada
    completa de cada configuración probada (incluida la base y la final).
    """
    rejilla = rejilla or REJILLA[tipo]
    base_cfg = base or config_base(tipo)
    actual, cache, tablas = base_cfg, {}, {}
    for hp, valores in rejilla.items():
        print(f"Hiperparámetro: {hp}")
        tablas[hp], actual = buscar_hiperparametro(tipo, X, y, folds, actual, hp, valores, cache, seed)
    cache["__base__"], cache["__final__"] = cache[clave(base_cfg)], cache[clave(actual)]
    return actual, tablas, cache


# ---------------------------------------------------------------- tablas y gráficos de la búsqueda
def formatear_tabla_cv(tabla):
    """Tabla legible de un hiperparámetro: media ± desv. [mín–máx] de val_loss, val_accuracy y val_F1."""
    def msr(prefijo, dec=4):
        return [f"{r[f'{prefijo}_media']:.{dec}f} ± {r[f'{prefijo}_desv']:.{dec}f} "
                f"[{r[f'{prefijo}_min']:.{dec}f}–{r[f'{prefijo}_max']:.{dec}f}]" for _, r in tabla.iterrows()]
    out = pd.DataFrame({
        "valor": [str(v) + (" (base)" if b else "") for v, b in zip(tabla["valor"], tabla["es_base"])],
        "val_loss": msr("val_loss"), "val_accuracy": msr("val_accuracy"), "val_F1 macro": msr("val_f1"),
        "brecha train−val (media)": tabla["brecha_media"].round(4),
        "épocas (media)": tabla["epocas_media"].round(1), "segundos/fold": tabla["segundos_media"].round(1),
        "dentro de 1 DE del mejor": np.where(tabla["dentro_1DE_del_mejor"], "Sí", "No"),
        "seleccionado": np.where(tabla["seleccionado"], "✔", ""),
    })
    out.index = [tabla["hiperparametro"].iloc[0]] * len(out)
    return out


def graficar_busqueda(tablas, tipo, archivo=None):
    """Un panel por hiperparámetro: val_loss medio ± 1 desv. estándar (barra) y rango mín–máx (línea fina)."""
    n = len(tablas)
    fig, ejes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), sharey=True)
    ejes = np.atleast_1d(ejes)
    for ax, (hp, t) in zip(ejes, tablas.items()):
        x = np.arange(len(t))
        ax.vlines(x, t["val_loss_min"], t["val_loss_max"], color="gray", lw=1, label="rango mín–máx")
        ax.errorbar(x, t["val_loss_media"], yerr=t["val_loss_desv"], fmt="o", capsize=5, color="#4C72B0",
                    label="media ± 1 DE")
        sel = t.index[t["seleccionado"]][0]
        ax.plot(sel, t.loc[sel, "val_loss_media"], "o", ms=13, mfc="none", mec="#C44E52", mew=2, label="seleccionado")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v).replace(" ", "") for v in t["valor"]], rotation=20, fontsize=8)
        ax.set_title(hp, fontsize=10)
        ax.grid(alpha=0.3)
    ejes[0].set_ylabel("val_loss (validación cruzada)")
    ejes[0].legend(fontsize=7)
    fig.suptitle(f"{tipo.upper()}: un hiperparámetro a la vez (5 folds)", y=1.03)
    plt.tight_layout()
    if archivo:
        save_fig(archivo)
    plt.show()


def tabla_cv_resumen(cv_por_nombre, dec=4):
    """Compara configuraciones (p. ej. base vs optimizada) en validación cruzada: media ± desv. [mín–máx]."""
    etiquetas = {"val_loss": "val_loss", "val_accuracy": "val_accuracy", "val_f1": "val_F1 macro",
                 "val_recall_min": "recall mínimo por raza (val)", "brecha": "brecha train−val",
                 "epocas": "épocas", "segundos": "segundos por fold"}
    return pd.DataFrame({nombre: {etq: formato_msr(cv[m], dec if m not in ("epocas", "segundos") else 1)
                                  for m, etq in etiquetas.items()}
                         for nombre, cv in cv_por_nombre.items()})


# ---------------------------------------------------------------- reentrenamiento con varias semillas y test
def evaluar_multisemilla(tipo, datos, etiquetas, config, semillas=SEMILLAS):
    """Reentrena `config` con cada semilla (mismos datos train/val) y evalúa en test.

    Devuelve (DataFrame con una fila por semilla, (resultado, evaluación) de la primera semilla). Esa primera
    corrida se usa como "el modelo" para matrices de confusión, Grad-CAM, McNemar, etc.
    """
    filas, representante = [], None
    for s in semillas:
        r = _entrenar_silencioso(tipo, datos, etiquetas, config, s)
        ev = evaluar_modelo(r, datos, etiquetas, n_rep=1)
        fila = dict(semilla=s, accuracy=ev["accuracy"], loss=ev["loss"], f1=ev["f1"], precision=ev["precision"],
                    recall=ev["recall"], auc_macro=ev["auc_macro"], recall_min=float(ev["recall_clase"].min()),
                    epocas=r["epocas"], segundos=r["segundos"])
        fila.update({f"recall_{b}": float(ev["recall_clase"][i]) for i, b in enumerate(BREEDS)})
        filas.append(fila)
        print(f"  [{tipo}] semilla {s}: accuracy test {ev['accuracy']:.4f} | F1 macro {ev['f1']:.4f}")
        if representante is None:
            representante = (r, ev)
    return pd.DataFrame(filas).set_index("semilla"), representante


def tabla_media_desv_rango(corridas_por_nombre, dec=4):
    """Auditoría de estabilidad en test: cada métrica como 'media ± desv [mín–máx]' entre semillas."""
    metricas = {"accuracy": "Accuracy (test)", "loss": "Pérdida (test)", "precision": "Precision macro",
                "recall": "Recall macro", "f1": "F1 macro", "recall_min": "Recall mínimo por raza",
                "auc_macro": "ROC-AUC macro (OvR)"}
    return pd.DataFrame({nombre: {etq: formato_msr(df[m], dec) for m, etq in metricas.items()}
                         for nombre, df in corridas_por_nombre.items()})


def tabla_recall_por_raza(corridas_por_nombre, dec=3):
    """Recall de cada raza entre semillas: 'media ± desv [mín–máx]'. Muestra en qué razas el modelo es inestable."""
    return pd.DataFrame({nombre: {b: formato_msr(df[f"recall_{b}"], dec) for b in BREEDS}
                         for nombre, df in corridas_por_nombre.items()})


def graficar_estabilidad(corridas_por_nombre, metrica="accuracy", archivo=None):
    """Diagrama de cajas de una métrica entre semillas, con cada semilla como punto."""
    nombres = list(corridas_por_nombre)
    datos = [corridas_por_nombre[n][metrica].values for n in nombres]
    plt.figure(figsize=(1.9 * len(nombres) + 2, 4))
    plt.boxplot(datos, showmeans=True)
    for i, d in enumerate(datos, start=1):
        plt.scatter(np.full(len(d), i), d, color="#4C72B0", zorder=3, s=18)
    plt.ylabel(f"{metrica} en test")
    plt.title(f"Estabilidad entre {len(datos[0])} semillas (caja = rango intercuartil, triángulo = media)")
    plt.xticks(range(1, len(nombres) + 1), nombres, rotation=15, fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if archivo:
        save_fig(archivo)
    plt.show()

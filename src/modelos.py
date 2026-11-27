"""Etapa 4 · Construcción del modelo: MLP, CNN, métricas macro y compilación común."""

import tensorflow as tf
from tensorflow.keras import layers

from src.config import CONFIG, MODELOS_CONFIG, NUM_CLASSES, SEED
from src.utils import fijar_semilla


class MacroMetric(tf.keras.metrics.Metric):
    """Precision, recall o F1 macro calculados a partir de la matriz de confusión acumulada en la época.

    Permite seguir estas métricas durante el entrenamiento usando sparse_categorical_crossentropy.
    mode: "precision", "recall" o "f1".
    """

    def __init__(self, num_classes, mode="f1", name=None, **kwargs):
        super().__init__(name=name or mode, **kwargs)
        self.num_classes = num_classes
        self.mode = mode
        self.cm = self.add_weight(name="cm", shape=(num_classes, num_classes), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        self.cm.assign_add(tf.math.confusion_matrix(y_true, y_pred, num_classes=self.num_classes, dtype=tf.float32))

    def result(self):
        tp = tf.linalg.diag_part(self.cm)
        fp = tf.reduce_sum(self.cm, axis=0) - tp
        fn = tf.reduce_sum(self.cm, axis=1) - tp
        prec = tf.math.divide_no_nan(tp, tp + fp)
        rec = tf.math.divide_no_nan(tp, tp + fn)
        f1 = tf.math.divide_no_nan(2 * prec * rec, prec + rec)
        return tf.reduce_mean({"precision": prec, "recall": rec, "f1": f1}[self.mode])

    def reset_state(self):
        self.cm.assign(tf.zeros_like(self.cm))


def build_mlp(input_dim, num_classes=NUM_CLASSES, units=(128, 64, 32), dropout=0.3):
    """Perceptrón multicapa: capas Dense(ReLU) con Dropout opcional y salida softmax."""
    capas = [tf.keras.Input(shape=(input_dim,))]
    for u in units:
        capas.append(layers.Dense(u, activation="relu"))
        if dropout > 0:
            capas.append(layers.Dropout(dropout))
    capas.append(layers.Dense(num_classes, activation="softmax"))
    return tf.keras.Sequential(capas, name="mlp")


def build_cnn(input_shape, num_classes=NUM_CLASSES, filtros=(32, 64, 128, 256), dropout=0.3, aumento=True,
              unidades_densa=64, pooling_final="flatten"):
    """CNN funcional: [aumento] + bloques Conv2D-BatchNorm-ReLU-MaxPool + Flatten/GAP + capas densas.

    Los valores por defecto corresponden a C4fr. Es un modelo funcional para poder extraer después
    las activaciones intermedias (mapas de características y Grad-CAM).
    """
    entrada = tf.keras.Input(shape=input_shape, name="imagen")
    x = entrada
    if aumento:                                    # solo actúan durante el entrenamiento
        x = layers.RandomFlip("horizontal", name="aug_giro")(x)
        x = layers.RandomRotation(0.05, name="aug_rotacion")(x)
        x = layers.RandomZoom(0.1, name="aug_zoom")(x)
    for i, f in enumerate(filtros, start=1):
        x = layers.Conv2D(f, (3, 3), padding="same", use_bias=False, name=f"conv_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"act_{i}")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool_{i}")(x)
    if pooling_final == "flatten":
        x = layers.Flatten(name="flatten")(x)
    elif pooling_final == "gap":
        x = layers.GlobalAveragePooling2D(name="gap")(x)
    else:
        raise ValueError("pooling_final debe ser 'flatten' o 'gap'")
    x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.Dense(unidades_densa, activation="relu", name="densa")(x)
    x = layers.Dropout(dropout, name="dropout_2")(x)
    salida = layers.Dense(num_classes, activation="softmax", name="salida")(x)
    return tf.keras.Model(entrada, salida, name="cnn")


def compilar_modelo(modelo, learning_rate=CONFIG["learning_rate"]):
    """Compila con Adam, entropía cruzada categórica y accuracy + precision, recall y F1 macro."""
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy",
                 MacroMetric(NUM_CLASSES, "precision", name="precision"),
                 MacroMetric(NUM_CLASSES, "recall", name="recall"),
                 MacroMetric(NUM_CLASSES, "f1", name="f1")],
    )
    return modelo


def construir_modelo(tipo, datos, seed=SEED, arquitectura=None, learning_rate=CONFIG["learning_rate"]):
    """Construye y compila desde cero el modelo 'mlp' o 'cnn' con la semilla fijada.

    arquitectura: diccionario opcional que reemplaza al de MODELOS_CONFIG (útil en la optimización).
    """
    fijar_semilla(seed)
    cfg = arquitectura if arquitectura is not None else MODELOS_CONFIG[tipo]["arquitectura"]
    forma = datos[tipo]["train"].shape[1:]
    if tipo == "mlp":
        modelo = build_mlp(forma[0], **cfg)
    elif tipo == "cnn":
        modelo = build_cnn(forma, **cfg)
    else:
        raise ValueError("tipo debe ser 'mlp' o 'cnn'")
    return compilar_modelo(modelo, learning_rate)

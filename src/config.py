"""Etapa 0 · Configuración central del pipeline.

Concentra la semilla, el tamaño de imagen, la partición, los hiperparámetros de entrenamiento,
los KPIs, la configuración de cada modelo y las rutas del proyecto. Para cambiar un valor basta
con modificarlo aquí: el resto de los módulos lo leen de este archivo.
"""

from pathlib import Path


CONFIG = {
    "seed": 42,
    "img_size": 64,                                   # imágenes de 64x64x3
    "breeds": ["samoyed", "bombay", "siamese", "yorkshire_terrier"],
    "test_size_inicial": 0.30,                        # 70 % train | 30 % (val + test)
    "test_size_final": 0.50,                          # el 30 % se reparte 15 % val | 15 % test
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 1e-3,                            # Adam
    "es_patience": 15,                                # Early Stopping sobre val_loss
    "rlrop": dict(factor=0.5, patience=5, min_lr=1e-5),   # ReduceLROnPlateau sobre val_loss
    "kpi_accuracy": 0.75,
    "kpi_recall_min": 0.65,
}

# Arquitectura y entrenamiento de cada modelo (elegidos con validación en la EP1 y la EP2; ver sección 4.3)
MODELOS_CONFIG = {
    "mlp": dict(nombre="MLP (A)",
                arquitectura=dict(units=(128, 64, 32), dropout=0.3),
                reducelr=False),
    "cnn": dict(nombre="CNN (C4fr)",
                arquitectura=dict(filtros=(32, 64, 128, 256), dropout=0.3, aumento=True,
                                  unidades_densa=64, pooling_final="flatten"),
                reducelr=True),
}

SEED        = CONFIG["seed"]
IMG_SIZE    = CONFIG["img_size"]
BREEDS      = CONFIG["breeds"]
NUM_CLASSES = len(BREEDS)
SPLITS      = ("train", "val", "test")

# ---------- Rutas del proyecto (relativas a la carpeta que contiene src/) ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, MODELS_DIR, FIGURES_DIR = ROOT / "data", ROOT / "models", ROOT / "images"
for _d in (DATA_DIR, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

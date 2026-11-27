# EP3 · Pipeline Integrado de Deep Learning (Grupo 9)

Clasificación de 4 razas del *Oxford-IIIT Pet* (samoyed, bombay, siamese, yorkshire_terrier) con una **MLP** y una **CNN**
bajo condiciones comparables. Asignatura TLY1101 · TensorFlow / Keras · semilla 42.

> Estado: versión reorganizada del pipeline (etapas 0 a 8 y cierre). Etapa 9 (optimización) agregada; pendiente el informe
> técnico completo de este README (problema de negocio, KPIs, fuentes de datos, EDA y CRISP-DM).

## Estructura

```
proyecto/
  README.md
  requirements.txt
  data/            <- dataset Oxford-IIIT Pet (el .zip o la carpeta images)
  notebooks/
    EP3_Pipeline_Grupo9.ipynb   <- ejecuta el pipeline completo e interpreta los resultados
  src/             <- código reutilizable, un módulo por etapa
    config.py            Etapa 0  configuración (CONFIG, MODELOS_CONFIG, rutas)
    utils.py             Etapa 0  save_fig, fijar_semilla
    carga.py             Etapa 1  carga de datos
    eda.py               Etapa 2  análisis exploratorio
    preprocesamiento.py  Etapa 3  carga de imágenes, partición, estandarización
    modelos.py           Etapa 4  MLP, CNN, métricas, compilación
    entrenamiento.py     Etapa 5  entrenamiento y callbacks
    regularizacion.py    Etapa 6  curvas y medidas de generalización
    evaluacion.py        Etapa 7  métricas, ROC-AUC, comparación MLP vs CNN
    auditoria.py         Etapa 8  errores, confianza, Grad-CAM, mapas de características
    optimizacion.py      Etapa 9  validación cruzada (5 folds), un hiperparámetro a la vez, media ± desv. [mín–máx]
    persistencia.py      Cierre   guardado de modelos y predicción
  models/          <- modelos entrenados (.keras) y preprocesamiento (.json)
  images/          <- figuras generadas por el notebook
```

## Cómo ejecutarlo

1. Copiar el `.zip` del dataset *Oxford-IIIT Pet* (o la carpeta `images`) dentro de `data/`.
2. **Google Colab:** subir y descomprimir este proyecto (por ejemplo en `/content/proyecto`), abrir
   `notebooks/EP3_Pipeline_Grupo9.ipynb`, activar GPU y ejecutar todas las celdas.
   El notebook localiza solo la carpeta `src/`; si no la encuentra, definir `RAIZ_MANUAL` en la primera celda de código.
3. **Local:** `pip install -r requirements.txt` y abrir el notebook desde `notebooks/`.

Si se edita un archivo de `src/` con el notebook abierto, reiniciar el entorno de ejecución.

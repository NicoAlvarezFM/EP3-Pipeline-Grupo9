# EP3 – Pipeline Integrado de Deep Learning: clasificación de mascotas con MLP y CNN

**Asignatura:** TLY1101 – Técnicas Avanzadas de Machine Learning I · **Evaluación Parcial N°3** · **Grupo 9**
**Dataset:** Oxford-IIIT Pet (subconjunto de 4 razas) · **Framework:** TensorFlow / Keras · **Semilla:** 42

Prototipo de un sistema que sugiere la raza de un animal a partir de una fotografía. El proyecto integra, en un único pipeline de funciones reutilizables, la carga de datos, el análisis exploratorio, el preprocesamiento, la construcción, el entrenamiento, la regularización, la evaluación, la auditoría y la optimización de dos arquitecturas (**MLP** y **CNN**), que se comparan bajo condiciones idénticas.

## Contenido

1. [Descripción del problema de negocio](#1-descripción-del-problema-de-negocio)
2. [Objetivos del proyecto](#2-objetivos-del-proyecto)
3. [Definición de KPIs](#3-definición-de-kpis)
4. [Fuentes de datos](#4-fuentes-de-datos)
5. [Preparación y análisis exploratorio (EDA)](#5-preparación-y-análisis-exploratorio-eda)
6. [Metodología (CRISP-DM)](#6-metodología-crisp-dm)
7. [Arquitectura del pipeline](#7-arquitectura-del-pipeline)
8. [Modelos, regularización y optimización](#8-modelos-regularización-y-optimización)
9. [Resultados](#9-resultados)
10. [Auditoría, XAI y sesgos](#10-auditoría-xai-y-sesgos)
11. [Conclusiones y trabajo futuro](#11-conclusiones-y-trabajo-futuro)
12. [Estructura del repositorio](#12-estructura-del-repositorio)
13. [Cómo reproducir el proyecto](#13-cómo-reproducir-el-proyecto)
14. [Integrantes y referencias](#14-integrantes-y-referencias)

---

## 1. Descripción del problema de negocio

Identificar la raza de un animal a partir de una fotografía es una tarea que normalmente se hace de forma manual y depende de la experiencia de quien registra. Un sistema que sugiera la raza automáticamente serviría, por ejemplo, a:

- una **veterinaria**, que registra la raza de cada paciente en su ficha;
- un **refugio**, que cataloga a los animales que ingresan.

Este proyecto construye un **prototipo acotado** de ese sistema: distinguir entre 4 razas a partir de una imagen.

**Problema técnico.** Clasificación multiclase de imágenes en 4 razas: **samoyedo** (perro, pelaje blanco), **bombay** (gato, negro), **siamés** (gato, crema con puntas oscuras) y **yorkshire terrier** (perro, fuego con azul acero). La mezcla de dos perros y dos gatos con pelajes fáciles de confundir hace que un modelo que se guíe por el color o el fondo pueda equivocarse incluso entre especies.

**Por qué solo 4 razas.** El dataset completo tiene 37 razas. Se usó un subconjunto de 4 porque es la variante con la que el grupo comenzó en la Evaluación Parcial 1 (MLP) y se mantuvo en las siguientes para conservar la **trazabilidad**, y para que la comparación MLP vs CNN no se distorsione por un cambio de datos.

## 2. Objetivos del proyecto

**Objetivo general.** Implementar un Pipeline Integrado de Deep Learning que cargue, explore, preprocese, entrene, regularice, evalúe, audite y optimice dos arquitecturas (MLP y CNN) bajo condiciones comparables, y justificar con evidencia experimental cuál es la mejor solución.

**Objetivos específicos**

1. Organizar el flujo completo en funciones reutilizables y documentadas.
2. Preprocesar las imágenes sin fuga de información y con la misma partición para ambos modelos.
3. Entrenar MLP y CNN con el mismo protocolo y analizar el efecto de las técnicas de regularización.
4. Evaluar con accuracy, precision, recall, F1, matriz de confusión y ROC-AUC, y comparar ambos modelos con una prueba estadística pareada (McNemar).
5. Auditar el modelo con herramientas XAI (Grad-CAM, mapas de características), analizar su confianza e identificar sesgos.
6. Optimizar hiperparámetros con experimentos controlados (validación cruzada, un hiperparámetro a la vez).

## 3. Definición de KPIs

| KPI | Meta | Por qué |
|---|---|---|
| Accuracy en test | ≥ 75 % | El dataset está balanceado, por lo que el accuracy es interpretable. |
| Recall mínimo por raza en test | ≥ 0,65 | Evita que el modelo sea bueno en promedio pero falle en una raza específica. |

**Estado de los KPIs (ejecución registrada, semilla 42):**

| KPI | CNN (C4fr) | MLP (A) |
|---|---|---|
| Accuracy en test | **88,33 %** ✔ | 75,83 % ✔ |
| Recall mínimo por raza | **0,73** ✔ | 0,53 ✘ (siamés) |

## 4. Fuentes de datos

- **Dataset:** [The Oxford-IIIT Pet Dataset](https://www.kaggle.com/datasets/tanlikesmath/the-oxfordiiit-pet-dataset) (7.349 imágenes, 37 clases; fotografías reales con variabilidad de pose, iluminación y fondo).
- **Subconjunto utilizado:** 4 razas (samoyed, bombay, siamese, yorkshire_terrier), **200 imágenes por raza, 800 en total**.
- **Ubicación esperada:** `data/The Oxford-IIIT Pet Dataset.zip` (el notebook lo descomprime de forma segura si hace falta) o la carpeta `data/images/`.

## 5. Preparación y análisis exploratorio (EDA)

### Hallazgos del EDA y su consecuencia en el pipeline

| Hallazgo | Consecuencia |
|---|---|
| 800 imágenes, 200 por raza (balance perfecto). | No se necesitan pesos por clase; partición **estratificada**. |
| Pocas imágenes para entrenar (560 tras la partición). | Alto riesgo de sobreajuste → regularización (Dropout, Early Stopping y, en la CNN, aumento de datos y BatchNorm). |
| Tamaños variables (mediana 500×375 px) y 93 % no cuadradas. | Se redimensiona todo a 64×64, lo que **deforma la proporción** (limitación declarada). |
| Todas las imágenes están en RGB y las 800 se leyeron sin error. | No fue necesario convertir canales ni descartar imágenes. |
| Fondos variados (nieve, pasto, interiores) y colores típicos por raza. | **Hipótesis de sesgo:** el modelo podría guiarse por color y fondo más que por la forma del animal. Se contrasta en la auditoría. |

### Transformación de datos

1. **Carga y redimensionado** a 64×64 (interpolación bilineal, RGB) y escala de píxeles a [0, 1].
2. **División estratificada 70 / 15 / 15** (560 / 120 / 120 imágenes) con semilla 42, sin solapamiento entre conjuntos.
3. **Estandarización** con media y desviación calculadas **solo con train** (0,4340 / 0,2686) y aplicadas a validación y test, para evitar fuga de información.
4. **Formato según arquitectura:** el MLP recibe vectores de 12.288 valores (imagen aplanada); la CNN recibe tensores de 64×64×3. Es lo único que cambia entre ambos caminos.
5. El **aumento de datos** de la CNN está dentro del modelo y solo actúa al entrenar: validación y test siempre ven las imágenes originales.

## 6. Metodología (CRISP-DM)

| Fase de CRISP-DM | Dónde se aborda |
|---|---|
| 1. Comprensión del negocio | Problema de negocio, objetivos y KPIs (secciones 1 a 3). |
| 2. Comprensión de los datos | Etapa 1 (carga) y etapa 2 (EDA). |
| 3. Preparación de los datos | Etapa 3: redimensionado, partición estratificada y estandarización sin fuga. |
| 4. Modelado | Etapas 4, 5 y 6 (construcción, entrenamiento, regularización) y etapa 9 (optimización). |
| 5. Evaluación | Etapa 7 (métricas, ROC-AUC, McNemar, KPIs), etapa 8 (auditoría, XAI, sesgos) y sección 9.7 (comparación final). |
| 6. Despliegue | Guardado de modelos y predicción desde archivos de imagen. Es solo un prototipo, no un despliegue en producción. |

CRISP-DM es iterativo: los hallazgos del EDA generan hipótesis de sesgo que se contrastan en la auditoría, y los problemas que detecta la auditoría alimentan la optimización y las mejoras propuestas.

## 7. Arquitectura del pipeline

Cada etapa es un módulo de `src/`. El notebook solo los importa y ejecuta, mostrando resultados, tablas, figuras e interpretaciones. **MLP y CNN pasan por las mismas funciones**, por lo que la comparación es objetiva por construcción.

| # | Etapa | Módulo (`src/`) | Propósito |
|---|---|---|---|
| 0 | Configuración | `config.py`, `utils.py` | Concentra semilla, tamaño de imagen, partición, hiperparámetros y KPIs. |
| 1 | Carga de datos | `carga.py` | Localiza el dataset y construye la lista `(ruta, etiqueta)`. |
| 2 | EDA | `eda.py` | Balance de clases, ejemplos y tamaños. Justifica el preprocesamiento. |
| 3 | Preprocesamiento | `preprocesamiento.py` | Redimensionado, partición, estandarización sin fuga. |
| 4 | Construcción del modelo | `modelos.py` | Define MLP y CNN con la misma pérdida, optimizador y métricas. |
| 5 | Entrenamiento | `entrenamiento.py` | Mismo protocolo para ambos; registra historia y tiempos. |
| 6 | Regularización | `regularizacion.py` | Curvas de aprendizaje y tabla de generalización. |
| 7 | Evaluación | `evaluacion.py` | Métricas, ROC-AUC, comparación MLP vs CNN, McNemar, KPIs. |
| 8 | Auditoría | `auditoria.py` | Errores, Grad-CAM, mapas de características, calibración y sesgos. |
| 9 | Optimización | `optimizacion.py` | Validación cruzada, estabilidad con 5 semillas, comparación final. |
| — | Cierre | `persistencia.py` | Guardado, recarga y predicción. |

## 8. Modelos, regularización y optimización

### Modelos

| | MLP (A) | CNN (C4fr) |
|---|---|---|
| Arquitectura | Capas densas 128-64-32, Dropout 0,3 | 4 bloques convolucionales 32-64-128-256, BatchNorm, `Flatten`, aumento de datos |
| Parámetros | 1.583.460 | 652.324 (59 % menos) |
| Entrenamiento | Adam 0,001, batch 32, hasta 100 épocas, Early Stopping (`val_loss`, paciencia 15) | Igual, más `ReduceLROnPlateau` |
| Tiempo de entrenamiento | 22 s | 39 s |

La elección de cada arquitectura se hizo **solo con el conjunto de validación** (MLP: 5 configuraciones en la EP1; CNN: 9 configuraciones en la EP2).

### Técnicas de regularización

Dropout, Early Stopping, aumento de datos (CNN), Batch Normalization (CNN) y `ReduceLROnPlateau` (CNN). Su impacto se mide con curvas de aprendizaje y comparaciones controlables en validación. **El aumento de datos fue la técnica con mayor efecto**; Dropout frenó el sobreajuste temprano en ambos modelos y `ReduceLROnPlateau` estabilizó la validación de la CNN.

### Optimización de hiperparámetros

Validación cruzada de **5 folds** estratificados sobre train + val (680 imágenes), con test intacto. Se varió **un hiperparámetro a la vez** (2 valores nuevos por cada uno):

| Modelo | Hiperparámetros evaluados |
|---|---|
| MLP | `learning_rate` (3e-4, 1e-3, 3e-3), `batch_size` (16, 32, 64), `dropout` (0,2, 0,3, 0,4), `units` (64-32-16, 128-64-32, 256-128-64) |
| CNN | `learning_rate`, `batch_size`, `dropout`, `unidades_densa` (32, 64, 128) |

**Resultado:** ninguna alternativa mejoró a la configuración base por más de 1 desviación estándar, por lo que las configuraciones finales son las base. Esto se interpreta como evidencia de que la configuración original ya estaba bien elegida.

## 9. Resultados

### Comparación en test (semilla 42)

| Métrica | MLP (A) | CNN (C4fr) | Diferencia |
|---|---|---|---|
| Accuracy | 75,83 % (91/120) | **88,33 %** (106/120) | +12,5 pts |
| Pérdida | 0,818 | **0,453** | −0,365 |
| F1 macro | 0,750 | **0,882** | +0,132 |
| ROC-AUC macro | 0,906 | **0,972** | +0,066 |
| Recall mínimo por raza | 0,53 (siamés) | **0,73** (samoyed) | +0,20 |

### Estabilidad (media ± DE [mín–máx], 5 semillas)

| Métrica | MLP | CNN base | CNN optimizada |
|---|---|---|---|
| Accuracy | 70,0 % ± 4,3 [64,2–75,8] | 87,0 % ± 2,0 [84,2–89,2] | 86,0 % ± 3,5 [80,0–89,2] |

Los rangos de MLP y CNN no se traslapan: la ventaja de la CNN **no depende de la semilla**.

### Significancia estadística

Prueba de McNemar exacta: la CNN acierta en 22 imágenes donde el MLP falla, y el MLP en 7 donde falla la CNN (**p = 0,008**, diferencia significativa).

### Arquitectura seleccionada: **CNN (C4fr)**

Supera al MLP en desempeño, con menos parámetros, y es la única que cumple ambos KPIs. El MLP solo alcanza el de accuracy y únicamente con la semilla 42.

## 10. Auditoría, XAI y sesgos

- **Análisis de errores:** la CNN comete 14 errores (el MLP, 29). Un 57 % de los de la CNN cruza especies (79 % en el MLP). El par más confundido de la CNN es samoyed → yorkshire_terrier.
- **XAI:** se implementaron **Grad-CAM** y **mapas de características** sobre la CNN. En el MLP no fue posible aplicar un método equivalente, lo que es en sí mismo un punto a favor de la CNN en explicabilidad.
- **Sesgo de fondo:** los análisis apuntan a que la CNN a veces se apoya en el fondo y en el color dominante más que en el animal, como se había hipotetizado en el EDA.
- **Calibración:** la CNN se equivoca con mucha confianza (6 de sus 14 errores superan el 90 %); se midió el ECE y la confianza en aciertos vs errores.
- **Implicancias éticas:** por lo anterior, se recomienda usarla como **asistente con revisión humana**, no para decisiones con consecuencias (adopciones restringidas por raza, primas de seguro, decisiones clínicas).
- **Medidas de mitigación propuestas:** recortar al animal con las anotaciones del dataset, aumentar con color y brillo, calibrar probabilidades y rechazar predicciones de baja confianza.

## 11. Conclusiones y trabajo futuro

**Fortalezas.** Pipeline modular de 12 módulos y un único punto de configuración; comparación objetiva MLP vs CNN con el mismo protocolo, partición y métricas; decisiones respaldadas con validación cruzada, múltiples semillas y prueba estadística.

**Limitaciones.**
- Dataset pequeño (800 imágenes) y solo 4 razas; el resultado de una sola partición puede variar.
- Redimensionar a 64×64 deforma las proporciones.
- La CNN depende parcialmente del fondo y es sobreconfiada en sus errores.
- La búsqueda de hiperparámetros fue de un factor a la vez y no exploró interacciones.

**Próximos pasos.** Recortar al animal, aumentar con color y brillo, calibrar y rechazar predicciones inciertas, probar *transfer learning* y evaluar con varias particiones para medir la variabilidad por datos.

## 12. Estructura del repositorio

```
EP3-Pipeline-Grupo9/
├── README.md              <- este informe técnico
├── requirements.txt       <- librerías necesarias
├── .gitignore             <- excluye el dataset (data/*) y los .zip
├── data/                  <- dataset Oxford-IIIT Pet (.zip o carpeta 'images')
├── notebooks/             <- EP3_Pipeline_Grupo9.ipynb
├── src/                   <- código reutilizable, un módulo por etapa
│   ├── config.py  utils.py  carga.py  eda.py  preprocesamiento.py
│   ├── modelos.py  entrenamiento.py  regularizacion.py  evaluacion.py
│   └── auditoria.py  optimizacion.py  persistencia.py
├── models/                <- modelos entrenados (.keras) y preprocesamiento (.json)
└── images/                <- figuras generadas por el notebook
```

## 13. Cómo reproducir el proyecto

**Requisitos.** Las librerías están en `requirements.txt`: `tensorflow`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy` y `pillow`. La ejecución registrada se hizo en **Google Colab con GPU** (Python 3.13, TensorFlow 2.21.0).

> **Dato importante:** el dataset **no está incluido en el repositorio** (`.gitignore` excluye `data/*` y `*.zip` por su tamaño). Hay que descargarlo y dejarlo en `data/`. Las carpetas `models/` e `images/` quedan vacías hasta ejecutar el notebook, que las llena con los modelos entrenados y las figuras.

### Opción A: Google Colab (la usada en este trabajo)

1. Descargar el dataset desde [Kaggle](https://www.kaggle.com/datasets/tanlikesmath/the-oxfordiiit-pet-dataset) (`The Oxford-IIIT Pet Dataset.zip`) y dejarlo en tu Google Drive (en `MyDrive`).
2. Descargar este repositorio como `.zip`, subirlo a Colab y descomprimirlo en `/content/proyecto`.
3. Abrir `notebooks/EP3_Pipeline_Grupo9.ipynb` y activar **GPU** (Entorno de ejecución → Cambiar tipo de entorno).
4. Ejecutar todas las celdas en orden. El notebook monta Drive y copia el dataset a `data/`. Si no encuentra la carpeta `src/`, definir `RAIZ_MANUAL` en la primera celda de código.

### Opción B: local

```bash
git clone https://github.com/NicoAlvarezFM/EP3-Pipeline-Grupo9.git
cd EP3-Pipeline-Grupo9
pip install -r requirements.txt
```

Dejar `The Oxford-IIIT Pet Dataset.zip` (o la carpeta `images`) dentro de `data/` y abrir el notebook desde `notebooks/`. Las celdas que montan Google Drive son específicas de Colab y hay que omitirlas o adaptarlas en un entorno local.

### Notas

- Todo usa la semilla 42, por lo que los resultados son reproducibles. Pequeñas variaciones son normales al entrenar en GPU.
- Para cambiar un hiperparámetro basta con modificar `CONFIG` o `MODELOS_CONFIG` en `src/config.py`. Si se edita un archivo de `src/` con el notebook abierto, hay que reiniciar el entorno de ejecución.
- La etapa 9 (validación cruzada y 5 semillas) es la más lenta del notebook.

## 14. Integrantes y referencias

**Integrantes (Grupo 9):** Nicolás Álvarez - Bastián Bravo

**Referencias**

- Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). *Cats and Dogs*. IEEE CVPR. Dataset Oxford-IIIT Pet.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*.
- Documentación de TensorFlow/Keras: <https://www.tensorflow.org>

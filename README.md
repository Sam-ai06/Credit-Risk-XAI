# Credit Risk XAI

### Explainable Machine Learning for Credit Risk Assessment and Loan Default Prediction

[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-green)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red?logo=streamlit)](https://streamlit.io/)

**Credit Risk XAI** es un proyecto de Machine Learning orientado a la evaluación del riesgo crediticio y la predicción de incumplimiento de préstamos (*loan default prediction*).

El proyecto combina técnicas de análisis exploratorio de datos, aprendizaje supervisado, evaluación comparativa de modelos y Explainable Artificial Intelligence (XAI), con el propósito de desarrollar modelos predictivos cuyos resultados puedan ser interpretados y analizados.

Además, incorpora un simulador interactivo desarrollado con Streamlit que permite evaluar solicitudes de crédito y visualizar los factores que influyen en las predicciones mediante SHAP.

---

## Tabla de contenidos

1. [Objetivos del proyecto](#objetivos-del-proyecto)
2. [Dataset](#dataset)
3. [Metodología](#metodología)
4. [Modelos y evaluación](#modelos-y-evaluación)
5. [Explainable AI con SHAP](#explainable-ai-con-shap)
6. [Simulador interactivo](#simulador-interactivo)
7. [Estructura del repositorio](#estructura-del-repositorio)
8. [Instalación y ejecución](#instalación-y-ejecución)
9. [Resultados y limitaciones](#resultados-y-limitaciones)
10. [Tecnologías utilizadas](#tecnologías-utilizadas)
11. [Contribuciones](#contribuciones)
12. [Referencias](#referencias)

---

## Objetivos del proyecto

### Objetivo general

Desarrollar un sistema de evaluación de riesgo crediticio mediante algoritmos de Machine Learning, incorporando herramientas de interpretabilidad que permitan comprender los factores que influyen en las predicciones.

### Objetivos específicos

- Analizar y preparar información histórica de solicitudes de crédito.
- Identificar patrones y relaciones entre las características de los solicitantes y el incumplimiento de préstamos.
- Implementar y comparar diferentes algoritmos de clasificación.
- Evaluar el rendimiento de los modelos mediante métricas estadísticas.
- Aplicar técnicas de regularización para estudiar y controlar el sobreajuste.
- Incorporar herramientas de Explainable AI para interpretar las predicciones.
- Desarrollar una interfaz interactiva que facilite la evaluación y visualización de resultados.

---

## Dataset

El proyecto utiliza el dataset **HMEQ (Home Equity)**, disponible públicamente en Kaggle.

Fuente: [HMEQ Dataset - Kaggle](https://www.kaggle.com/datasets/ajay1735/hmeq-data)

El conjunto de datos contiene información histórica de solicitudes de préstamos respaldados por el patrimonio de una vivienda.

Entre las variables disponibles se encuentran:

| Variable | Descripción |
|---|---|
| `BAD` | Indicador de incumplimiento del préstamo. |
| `LOAN` | Importe del préstamo solicitado. |
| `MORTDUE` | Saldo hipotecario pendiente. |
| `VALUE` | Valor de la propiedad. |
| `REASON` | Motivo del préstamo. |
| `JOB` | Ocupación del solicitante. |
| `YOJ` | Años de antigüedad laboral. |
| `DEROG` | Número de registros derogatorios de crédito. |
| `DELINQ` | Número de líneas de crédito morosas. |
| `CLAGE` | Antigüedad de las líneas de crédito. |
| `NINQ` | Número de consultas crediticias recientes. |
| `CLNO` | Número de líneas de crédito. |
| `DEBTINC` | Relación entre deuda e ingresos. |

La variable objetivo es `BAD`:

- `BAD = 0`: préstamo sin incumplimiento registrado.
- `BAD = 1`: préstamo con incumplimiento registrado.

### Preparación de los datos

El procesamiento inicial contempla:

- Inspección de valores faltantes.
- Eliminación de registros con ausencia excesiva de información.
- Análisis estadístico y exploratorio.
- Identificación de posibles inconsistencias.
- Ingeniería de características.
- Generación de indicadores de ausencia de información.

Se eliminaron 283 registros de los 5960 originales, conservando 5677 observaciones para el análisis posterior.

También se implementó una segmentación exploratoria mediante K-Means, comparando diferentes cantidades de clústeres mediante métricas de silueta.

La configuración seleccionada fue `k = 4`.

**Importante:** los grupos obtenidos mediante K-Means son exploratorios y no representan categorías de riesgo crediticio.

---

## Metodología

El desarrollo se organiza en dos grandes etapas.

### 1. Limpieza y análisis exploratorio

Implementada en:

`notebooks/01-loadTransform.ipynb`

Esta etapa contempla:

1. Carga del dataset original.
2. Inspección de la estructura y calidad de los datos.
3. Tratamiento de registros con ausencia excesiva de información.
4. Análisis de distribuciones y relaciones entre variables.
5. Ingeniería de características.
6. Segmentación exploratoria mediante K-Means.
7. Exportación de los datos procesados.

Archivos generados:

- `outputs/hmeq_limpio.parquet`
- `outputs/hmeq_con_grupos.parquet`
- `outputs/grupos_kmeans_k4/`
- `outputs/kmeans_codo.png`
- `outputs/kmeans_silueta.png`

### 2. Construcción y evaluación de modelos

Implementada en:

`notebooks/modelo-regresión.ipynb`

En esta etapa se construyen modelos de clasificación para estimar el riesgo de incumplimiento.

El procedimiento incluye:

- Separación estratificada de entrenamiento y prueba (80/20).
- Codificación de variables categóricas mediante One-Hot Encoding.
- Tratamiento de valores faltantes.
- Entrenamiento de modelos.
- Evaluación mediante métricas de clasificación.
- Comparación de resultados.
- Experimentación con técnicas de regularización.
- Interpretación de predicciones mediante SHAP.

Se utiliza una semilla aleatoria de `865` para mantener la reproducibilidad de la partición.

---

## Modelos y evaluación

Se experimentó con diferentes algoritmos de clasificación:

| Modelo | Descripción |
|---|---|
| Regresión logística | Modelo lineal utilizado como referencia. |
| Random Forest | Ensamble de árboles de decisión. |
| LightGBM | Algoritmo de Gradient Boosting optimizado. |
| CatBoost | Algoritmo de Gradient Boosting con soporte para variables categóricas. |

También se desarrollaron variantes regularizadas de algunos modelos para estudiar su comportamiento y reducir el sobreajuste.

### Métricas de evaluación

Se utilizan principalmente:

- **AUC-ROC:** capacidad del modelo para distinguir entre las clases.
- **Gini:** medida de discriminación derivada del AUC.
- **KS:** diferencia máxima entre las distribuciones acumuladas de las clases.
- **Recall:** proporción de incumplimientos identificados correctamente.
- **Precision:** proporción de predicciones positivas que corresponden a incumplimientos reales.

### Comparación mediante validación cruzada

Los resultados registrados en `models/comparacion_cv.csv` son:

| Modelo | AUC medio | Desv. AUC |
|---|---:|---:|
| LightGBM original | **0.9550** | 0.0081 |
| CatBoost original | 0.9432 | 0.0076 |
| Random Forest original | 0.9347 | 0.0092 |
| LightGBM regularizado | 0.9196 | 0.0098 |
| CatBoost regularizado | 0.9066 | 0.0095 |
| Random Forest regularizado | 0.8829 | 0.0105 |

Según estos resultados, LightGBM original obtuvo el mejor AUC medio de validación cruzada entre los modelos comparados.

### Resultados en el conjunto de prueba

El modelo LightGBM original presenta las siguientes métricas:

| Métrica | Resultado |
|---|---:|
| AUC | 0.9595 |
| Gini | 0.9190 |
| KS | 0.8421 |

La evaluación utiliza un conjunto de prueba independiente del entrenamiento.

**Nota:** el modelo original presenta una brecha considerable entre sus métricas de entrenamiento y prueba. Por ello, el análisis de generalización y el posible sobreajuste deben considerarse al interpretar sus resultados.

---

## Explainable AI con SHAP

Una de las características principales del proyecto es la incorporación de técnicas de interpretabilidad mediante **SHAP (SHapley Additive exPlanations)**.

SHAP permite analizar cómo contribuye cada variable a una predicción individual, proporcionando una explicación de los factores que aumentan o disminuyen el resultado del modelo.

En el proyecto se utiliza `TreeExplainer` para interpretar los modelos basados en árboles.

Entre las funcionalidades implementadas se encuentran:

- Identificación de las variables que más influyen en una predicción.
- Visualización de contribuciones positivas y negativas.
- Generación de gráficos Waterfall.
- Comparación de factores que incrementan o reducen el puntaje de riesgo.

### Ejemplo de interpretación

El gráfico Waterfall permite observar cómo las contribuciones individuales de las variables modifican el resultado respecto al valor base del modelo.

![Ejemplo de explicación SHAP](app/ejemplo_waterfall.png)

Este mecanismo facilita comprender no solamente qué resultado produce el modelo, sino también qué características contribuyeron a obtenerlo.

---

## Simulador interactivo

El proyecto incorpora una aplicación desarrollada con **Streamlit**, que permite utilizar los modelos entrenados mediante una interfaz gráfica.

### Funcionalidades

- Formulario para ingresar información de una solicitud de crédito.
- Tratamiento de variables no disponibles.
- Generación de las características necesarias para el modelo.
- Cálculo del puntaje de riesgo.
- Visualización del dictamen según el umbral configurado.
- Explicación individual de las predicciones mediante SHAP.
- Identificación de los principales factores que incrementan o reducen el riesgo.
- Selección de casos de demostración provenientes del conjunto de prueba.

La aplicación utiliza el mismo procedimiento de transformación de características empleado durante el entrenamiento, con el objetivo de mantener la consistencia entre ambos procesos.

### Ejecutar el simulador

Consulta la sección de instalación y ejecución para iniciar la aplicación localmente.

---

## Estructura del repositorio

```text
Credit-Risk-XAI/
│
├── app/
│   ├── app.py
│   ├── entrada.py
│   ├── prediccion.py
│   ├── explicacion.py
│   ├── casos.py
│   ├── exportar_modelo.py
│   ├── comparar_modelos_cv.py
│   ├── generar_casos_demo.py
│   ├── generar_requirements.py
│   ├── probar_entrada.py
│   ├── probar_casos.py
│   ├── probar_shap.py
│   ├── casos_demo.csv
│   ├── ejemplo_waterfall.png
│   ├── requirements.txt
│   └── DOCUMENTACION.md
│
├── input/
│   └── hmeq.csv
│
├── models/
│   ├── modelos_disponibles.json
│   ├── comparacion_cv.csv
│   ├── light-gbm-original.joblib
│   ├── light-gbm-original_meta.json
│   ├── light-gbm-regularizado.joblib
│   └── light-gbm-regularizado_meta.json
│
├── notebooks/
│   ├── 01-loadTransform.ipynb
│   └── modelo-regresión.ipynb
│
├── outputs/
│   ├── hmeq_limpio.parquet
│   ├── hmeq_con_grupos.parquet
│   ├── kmeans_codo.png
│   ├── kmeans_silueta.png
│   └── grupos_kmeans_k4/
│
├── .gitignore
└── README.md
```

---

## Instalación y ejecución

### Requisitos

- Python 3.14 o una versión compatible con las dependencias del proyecto.
- Git.
- pip.
- PowerShell en Windows para la ejecución del notebook de procesamiento.

### 1. Clonar el repositorio

```bash
git clone https://github.com/Sam-ai06/Credit-Risk-XAI.git

cd Credit-Risk-XAI
```

### 2. Crear un entorno virtual

Windows:

```powershell
python -m venv .venv

.venv\Scripts\activate
```

Linux / macOS:

```bash
python -m venv .venv

source .venv/bin/activate
```

### 3. Instalar las dependencias del simulador

```bash
pip install -r app/requirements.txt
```

### 4. Ejecutar el simulador

Desde la raíz del repositorio:

```bash
streamlit run app/app.py
```

Streamlit iniciará un servidor local y permitirá acceder a la interfaz desde el navegador.

### 5. Ejecutar las pruebas disponibles

Para comprobar la construcción de los datos de entrada:

```bash
python app/probar_entrada.py
```

Para verificar el flujo de predicción y los casos de demostración:

```bash
python app/probar_casos.py
```

Para verificar las explicaciones SHAP:

```bash
python app/probar_shap.py
```

Las pruebas que utilizan los modelos y sus dependencias deben ejecutarse con los archivos correspondientes disponibles en `models/`.

### 6. Comparar modelos

Para ejecutar el procedimiento de comparación mediante validación cruzada:

```bash
python app/comparar_modelos_cv.py
```

Los resultados se registran en:

`models/comparacion_cv.csv`

---

## Resultados y limitaciones

El proyecto demuestra la aplicación de diferentes algoritmos de Machine Learning a un problema de clasificación de riesgo crediticio, incorporando herramientas de interpretabilidad para analizar las predicciones.

Sin embargo, existen algunas consideraciones importantes:

1. **Datos históricos:** los patrones identificados corresponden al dataset HMEQ y no necesariamente representan el comportamiento de otras poblaciones o instituciones financieras.

2. **Valores faltantes:** la ausencia de información presenta una relación importante con el incumplimiento en el conjunto de datos. El modelo puede aprender estos patrones, por lo que deben interpretarse cuidadosamente.

3. **Sobreajuste:** las diferencias entre las métricas de entrenamiento y prueba requieren atención, especialmente en el modelo original.

4. **Calibración:** debido al uso de ponderación de clases durante el entrenamiento, el puntaje producido no debe interpretarse directamente como una probabilidad calibrada de incumplimiento.

5. **Uso experimental:** el sistema es un proyecto académico y no debe utilizarse como único criterio para tomar decisiones financieras reales.

6. **Interpretabilidad:** las explicaciones SHAP muestran cómo contribuyen las variables a las predicciones del modelo, pero no demuestran relaciones causales.

---

## Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal. |
| Pandas | Manipulación y análisis de datos. |
| NumPy | Operaciones numéricas. |
| Scikit-learn | Preprocesamiento, clasificación y evaluación. |
| LightGBM | Modelo de Gradient Boosting. |
| CatBoost | Modelo de Gradient Boosting. |
| SHAP | Interpretabilidad de modelos. |
| Matplotlib | Visualización de resultados. |
| Seaborn | Análisis exploratorio y visualización. |
| Streamlit | Desarrollo del simulador interactivo. |
| Joblib | Serialización y carga de modelos. |
| Git / GitHub | Control de versiones y colaboración. |

---

## Contribuciones

Las contribuciones son bienvenidas.

Para proponer mejoras o reportar problemas:

1. Crear un Issue describiendo la propuesta o el error.
2. Crear una rama independiente para desarrollar los cambios.
3. Realizar los cambios correspondientes.
4. Enviar un Pull Request explicando las modificaciones realizadas.

Se recomienda mantener la documentación y las pruebas actualizadas al incorporar nuevas funcionalidades.

---

## Referencias

- [HMEQ Dataset - Kaggle](https://www.kaggle.com/datasets/ajay1735/hmeq-data)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [CatBoost Documentation](https://catboost.ai/docs/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Credit Risk XAI**  
*Machine Learning · Explainable AI · Credit Risk Assessment*

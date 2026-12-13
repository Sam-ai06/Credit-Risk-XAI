"""
PASO 2b · Carga del modelo y predicción (sin Streamlit, para poder probarlo aparte).

Lee lo que exporta el notebook `modelo-regresión.ipynb` (celda final): Pipelines completos (.joblib), sus
metadatos (.json) y el listado `modelos_disponibles.json`.
Se ejecuta siempre con la RAÍZ del repo como carpeta de trabajo (rutas relativas).
"""
import json

import joblib
import sklearn

RUTA_MODELOS = "models/"
RUTA_MANIFIESTO = RUTA_MODELOS + "modelos_disponibles.json"


def cargar_todos():
    """
    {nombre: (pipeline, metadatos)} con los modelos que lista `models/modelos_disponibles.json`
    (lo escribe la celda final del notebook `modelo-regresión.ipynb`). El predeterminado va primero.
    Lanza FileNotFoundError si todavía no se ejecutó la exportación del notebook.
    """
    with open(RUTA_MANIFIESTO, encoding="utf-8") as f:
        manifiesto = json.load(f)
    modelos = {}
    for item in manifiesto["modelos"]:
        modelo = joblib.load(RUTA_MODELOS + item["archivo"])
        with open(RUTA_MODELOS + item["metadatos"], encoding="utf-8") as f:
            meta = json.load(f)
        modelos[item["nombre"]] = (modelo, meta)
    primero = manifiesto.get("modelo_predeterminado")
    if primero in modelos:
        modelos = {primero: modelos[primero], **{k: v for k, v in modelos.items() if k != primero}}
    return modelos


def cargar():
    """Devuelve (pipeline, metadatos) del modelo predeterminado. Lo usan los scripts de prueba."""
    nombre, (modelo, meta) = next(iter(cargar_todos().items()))
    return modelo, meta


def avisos_version(meta):
    """Avisa si scikit-learn difiere de la versión con la que se guardó el modelo."""
    guardada = meta.get("versiones", {}).get("scikit-learn")
    if guardada and guardada != sklearn.__version__:
        return [f"El modelo se guardó con scikit-learn {guardada} y aquí hay {sklearn.__version__}. "
                "Instala la misma versión (ver requirements.txt) para evitar resultados distintos."]
    return []


def alinear(modelo, fila):
    """
    Deja la fila con EXACTAMENTE las columnas (y el orden) que el modelo vio al entrenar.
    - Columnas que sobran en la fila (p. ej. si el equipo quitó YOJ_MONTHS): se descartan.
    - Columnas que faltan (p. ej. ratios nuevos): error claro, hay que actualizar entrada.py.
    """
    esperadas = list(modelo.feature_names_in_)
    faltan = [c for c in esperadas if c not in fila.columns]
    if faltan:
        raise ValueError(f"A la fila de entrada le faltan columnas que el modelo espera: {faltan}. "
                         "Actualiza app/entrada.py para que las construya.")
    return fila[esperadas]


def evaluar(modelo, fila, umbral):
    """Puntaje de riesgo (probabilidad de la clase BAD=1) y dictamen según el umbral."""
    puntaje = float(modelo.predict_proba(alinear(modelo, fila))[0, 1])
    return {"puntaje": puntaje, "umbral": float(umbral), "riesgo_alto": puntaje >= umbral}

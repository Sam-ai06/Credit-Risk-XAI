"""
PASO 2b · Carga del modelo y predicción (sin Streamlit, para poder probarlo aparte).

Lee lo que dejó `exportar_modelo.py`: el Pipeline completo y su JSON de metadatos.
Se ejecuta siempre con la RAÍZ del repo como carpeta de trabajo (rutas relativas).
"""
import json

import joblib
import sklearn

RUTA_MODELO = "models/modelo_final.joblib"
RUTA_META = "models/modelo_final_meta.json"


def cargar(ruta_modelo=RUTA_MODELO, ruta_meta=RUTA_META):
    """Devuelve (pipeline, metadatos). Lanza FileNotFoundError si aún no se exportó el modelo."""
    modelo = joblib.load(ruta_modelo)
    with open(ruta_meta, encoding="utf-8") as f:
        meta = json.load(f)
    return modelo, meta


# Modelos que la app puede mostrar: el final (siempre) y, si existe, el regularizado para compararlos.
RUTAS_MODELOS = [
    (RUTA_MODELO, RUTA_META),
    ("models/modelo_regularizado.joblib", "models/modelo_regularizado_meta.json"),
]


def cargar_todos():
    """{nombre: (pipeline, metadatos)} con los modelos exportados que existan (el final va primero)."""
    modelos = {}
    for ruta_modelo, ruta_meta in RUTAS_MODELOS:
        try:
            modelo, meta = cargar(ruta_modelo, ruta_meta)
        except FileNotFoundError:
            continue
        modelos[meta["modelo"]] = (modelo, meta)
    return modelos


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

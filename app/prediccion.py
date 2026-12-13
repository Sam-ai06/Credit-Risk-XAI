"""Carga de modelos exportados desde el notebook y predicción (sin Streamlit)."""
import json
from pathlib import Path

import joblib
import sklearn

RUTA_MANIFIESTO = Path("models/modelos_disponibles.json")
NOMBRE_POR_DEFECTO = "Light GBM (regularizado)"


def _leer_manifiesto(ruta_manifiesto):
    with Path(ruta_manifiesto).open(encoding="utf-8") as archivo:
        return json.load(archivo)


def listar_modelos(ruta_manifiesto=RUTA_MANIFIESTO):
    """Devuelve los nombres exportados, en el orden del manifiesto."""
    manifiesto = _leer_manifiesto(ruta_manifiesto)
    return [entrada["nombre"] for entrada in manifiesto["modelos"]]


def cargar(nombre=None, ruta_manifiesto=RUTA_MANIFIESTO):
    """Carga el Pipeline y sus metadatos. El predeterminado viene del manifiesto."""
    ruta_manifiesto = Path(ruta_manifiesto)
    manifiesto = _leer_manifiesto(ruta_manifiesto)
    disponibles = manifiesto["modelos"]
    if not disponibles:
        raise ValueError(f"No hay modelos registrados en {ruta_manifiesto}.")

    seleccionado = nombre or manifiesto.get("modelo_predeterminado", NOMBRE_POR_DEFECTO)
    entrada = next((item for item in disponibles if item["nombre"] == seleccionado), None)
    if entrada is None:
        raise ValueError(
            f"Modelo desconocido: {seleccionado!r}. Opciones: {[item['nombre'] for item in disponibles]}"
        )

    modelo = joblib.load(ruta_manifiesto.parent / entrada["archivo"])
    with (ruta_manifiesto.parent / entrada["metadatos"]).open(encoding="utf-8") as archivo:
        meta = json.load(archivo)
    if meta.get("modelo") != seleccionado:
        raise ValueError(f"Los metadatos no corresponden al modelo {seleccionado!r}.")
    return modelo, meta


def avisos_version(meta):
    """Avisa si scikit-learn difiere de la versión con la que se guardó el Pipeline."""
    guardada = meta.get("versiones", {}).get("scikit-learn")
    if guardada and guardada != sklearn.__version__:
        return [
            f"El modelo se guardó con scikit-learn {guardada} y aquí hay {sklearn.__version__}. "
            "Instala la misma versión para evitar incompatibilidades."
        ]
    return []


def alinear(modelo, fila):
    """Alinea la fila con las columnas y el orden que espera el Pipeline."""
    esperadas = list(modelo.feature_names_in_)
    faltan = [columna for columna in esperadas if columna not in fila.columns]
    if faltan:
        raise ValueError(
            f"A la fila de entrada le faltan columnas que el modelo espera: {faltan}. "
            "Actualiza app/entrada.py para que las construya."
        )
    return fila[esperadas]


def evaluar(modelo, fila, umbral):
    """Devuelve el puntaje de BAD=1 y el dictamen según el umbral."""
    fila_alineada = alinear(modelo, fila)
    clases = list(modelo[-1].classes_)
    if 1 not in clases:
        raise ValueError("El modelo cargado no contiene la clase BAD=1.")
    puntaje = float(modelo.predict_proba(fila_alineada)[0, clases.index(1)])
    return {"puntaje": puntaje, "umbral": float(umbral), "riesgo_alto": puntaje >= umbral}

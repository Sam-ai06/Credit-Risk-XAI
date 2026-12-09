"""
PASO 4 · Evaluación del simulador con solicitudes reales del conjunto de PRUEBA (sin Streamlit).

Recorre exactamente el mismo camino que un analista: datos crudos del CSV -> `construir_fila` ->
`evaluar`. Así se comprueba el simulador completo, no solo el modelo.
Las filas de prueba son las mismas del `train_test_split` de exportar_modelo.py (semilla 865), es decir
solicitudes que el modelo NO vio al entrenar.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

import entrada as E
import exportar_modelo as X
import prediccion as P

RUTA_CSV = "input/hmeq.csv"
VARIABLES = ["LOAN"] + E.NUMERICAS_OPCIONALES + E.CATEGORICAS


def fila_cruda(registro):
    """Fila del CSV -> diccionario del formulario (dato faltante = None)."""
    return {k: (None if pd.isna(registro[k]) else registro[k]) for k in VARIABLES}


def evaluar_test(modelo):
    """
    Devuelve un DataFrame con las solicitudes de prueba: ID_FILA, BAD real, las 12 variables crudas y dos
    puntajes: `puntaje` (camino del simulador) y `puntaje_matriz` (camino del notebook, con la matriz limpia).
    """
    y, Xm = X.cargar_datos()
    _, X_te, _, y_te = train_test_split(Xm, y, test_size=X.TEST_SIZE, stratify=y, random_state=X.SEMILLA, shuffle=True)
    p_matriz = modelo.predict_proba(P.alinear(modelo, X_te))[:, 1]
    crudo = pd.read_csv(RUTA_CSV)                      # el índice del CSV es el ID_FILA original
    filas = [E.construir_fila(fila_cruda(crudo.loc[i])) for i in X_te.index]
    p_app = modelo.predict_proba(P.alinear(modelo, pd.concat(filas, ignore_index=True)))[:, 1]
    out = crudo.loc[X_te.index, ["BAD"] + VARIABLES].copy()
    out.insert(0, "ID_FILA", X_te.index.to_numpy())
    out["puntaje"], out["puntaje_matriz"] = p_app, p_matriz
    return out.reset_index(drop=True)

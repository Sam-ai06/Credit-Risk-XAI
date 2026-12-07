"""
PASO 1 · Construcción de la fila de entrada del simulador (sin Streamlit).

Por qué existe este archivo
---------------------------
El modelo se entrenó con la matriz de `outputs/hmeq_limpio.parquet`, que NO es el CSV crudo:
tiene imputaciones, banderas `*_FALTANTE` y columnas derivadas. Si el simulador le pasara
al modelo solo lo que escribe el analista, las columnas no coincidirían y la predicción sería
incorrecta (o fallaría). Este módulo repite, para UN solicitante, exactamente la misma
transformación que hace `notebooks/01-loadTransform.ipynb` (secciones 8 y siguientes).

Se mantiene separado de `app.py` para poder probarlo sin abrir Streamlit.
No modifica ningún archivo existente del proyecto.
"""
import numpy as np
import pandas as pd

# --- Valores de reemplazo calculados en el entrenamiento (5677 filas conservadas) -------------
# Fuente: celda de "Limpieza definitiva" del notebook 01. Si el equipo cambia la política de
# imputación, hay que actualizar SOLO este diccionario.
REEMPLAZOS = {
    "MORTDUE": 0.0,
    "VALUE": 102783.76718682892,   # media de VALUE en las filas conservadas
    "YOJ": 0.0,
    "DEROG": 0,                    # mediana
    "DELINQ": 0,                   # mediana
    "NINQ": 1,                     # mediana
    "CLAGE": 0.0,
    "CLNO": 0,
}
# DEBTINC no se imputa en el parquet: conserva NaN (el pipeline del modelo la imputa con la
# mediana de train). Por eso aquí se deja como NaN cuando el analista no la conoce.

NUMERICAS_OPCIONALES = ["MORTDUE", "VALUE", "YOJ", "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC"]
CATEGORICAS = ["REASON", "JOB"]
CONTEOS = ["DEROG", "DELINQ", "NINQ", "CLNO"]
# Variables que en el CSV original tenían nulos (reciben bandera, igual que en el notebook 01).
CON_BANDERA = ["MORTDUE", "VALUE", "REASON", "JOB", "YOJ", "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC"]
# Las 8 variables del filtro de filas: el entrenamiento descartó filas con 4 o más nulos aquí.
FILTRO_8 = ["VALUE", "CLAGE", "NINQ", "CLNO", "YOJ", "DEROG", "DELINQ", "DEBTINC"]

OPCIONES = {
    "REASON": ["DebtCon", "HomeImp"],
    "JOB": ["Mgr", "Office", "Other", "ProfExe", "Sales", "Self"],
}
NO_ESPECIFICADO = "Not specified"

# Rango observado en entrenamiento (sirve para avisar de valores fuera de lo visto).
RANGOS = {
    "LOAN": (1100, 89900), "MORTDUE": (2063, 399550), "VALUE": (8000, 855909),
    "YOJ": (0, 41), "DEROG": (0, 10), "DELINQ": (0, 15), "CLAGE": (0, 1168.2),
    "NINQ": (0, 17), "CLNO": (0, 71), "DEBTINC": (0.5, 203.3),
}

COLUMNAS_MODELO = (
    ["LOAN", "MORTDUE", "VALUE", "REASON", "JOB", "YOJ", "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC"]
    + [f"{v}_FALTANTE" for v in CON_BANDERA]
    + ["YOJ_MONTHS", "CLAGE_MAYOR_900_MESES", "CLAGE_CLNO_REVISAR"]
)


def _falta(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or x == NO_ESPECIFICADO


def construir_fila(valores: dict) -> pd.DataFrame:
    """
    `valores`: diccionario con las 12 variables originales. Un dato desconocido se pasa como
    None (o NaN; para REASON/JOB también vale "Not specified").
    Devuelve un DataFrame de 1 fila con las mismas 26 columnas que el entrenamiento.
    """
    v = {k: (np.nan if _falta(valores.get(k)) else valores[k]) for k in
         ["LOAN"] + NUMERICAS_OPCIONALES}
    for c in CATEGORICAS:
        v[c] = NO_ESPECIFICADO if _falta(valores.get(c)) else valores[c]

    if np.isnan(v["LOAN"]):
        raise ValueError("LOAN (monto del préstamo) es obligatorio.")
    fila = {"LOAN": int(v["LOAN"])}
    # 1) banderas: se calculan ANTES de imputar, con el dato original
    banderas = {f"{c}_FALTANTE": int(_falta(valores.get(c))) for c in CON_BANDERA}
    # 2) imputación con los mismos reemplazos del entrenamiento
    for c in ["MORTDUE", "VALUE", "YOJ", "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO"]:
        x = REEMPLAZOS[c] if np.isnan(v[c]) else v[c]
        fila[c] = int(x) if c in CONTEOS else float(x)
    fila["DEBTINC"] = v["DEBTINC"]                       # conserva NaN
    fila["REASON"], fila["JOB"] = v["REASON"], v["JOB"]
    # 3) columnas derivadas (a partir del dato ORIGINAL, no del imputado)
    clage_orig, clno_orig = v["CLAGE"], v["CLNO"]
    fila["YOJ_MONTHS"] = fila["YOJ"] * 12
    fila["CLAGE_MAYOR_900_MESES"] = int((not np.isnan(clage_orig)) and clage_orig > 900)
    fila["CLAGE_CLNO_REVISAR"] = int((not np.isnan(clno_orig)) and clno_orig == 0
                                     and (not np.isnan(clage_orig)) and clage_orig > 0)
    fila.update(banderas)

    df = pd.DataFrame([fila])[COLUMNAS_MODELO]
    for c in ["CLNO", "DEROG", "DELINQ", "NINQ", "LOAN"]:
        df[c] = df[c].astype("int64")
    for c in [f"{x}_FALTANTE" for x in CON_BANDERA] + ["CLAGE_MAYOR_900_MESES", "CLAGE_CLNO_REVISAR"]:
        df[c] = df[c].astype("int8")
    return df


def advertencias(valores: dict) -> list:
    """Avisos que el simulador muestra al analista (no bloquean la predicción)."""
    avisos = []
    nulos = sum(_falta(valores.get(c)) for c in FILTRO_8)
    if nulos >= 4:
        avisos.append(
            f"Faltan {nulos} de 8 datos clave. El modelo se entrenó descartando solicitudes con 4 o más "
            "faltantes en estas variables, así que este resultado es poco fiable."
        )
    for c, (lo, hi) in RANGOS.items():
        x = valores.get(c)
        if not _falta(x) and (x < lo or x > hi):
            avisos.append(f"{c}={x} está fuera del rango visto en entrenamiento ({lo} a {hi}).")
    return avisos

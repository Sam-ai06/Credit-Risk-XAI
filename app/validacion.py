"""
Pruebas de los modelos con solicitudes reales y con solicitudes "muy similares" (sin Streamlit, para poder
probarlo aparte). Lo usan `validar_modelos.py` (genera los resultados) y `app.py` (los muestra).

Idea: un modelo que solo MEMORIZA rinde muy bien con las solicitudes que ya vio y mal con las nuevas o
ligeramente distintas. Por eso se mide (1) el rendimiento en solicitudes que no vio, (2) cuánto cambia su
decisión si se varían un poco los datos de una solicitud real y (3) si es capaz de "aprender" etiquetas al azar.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import entrada as E
import prediccion as P

VARIABLES = ["LOAN"] + E.NUMERICAS_OPCIONALES + E.CATEGORICAS
NUMERICAS = ["LOAN"] + E.NUMERICAS_OPCIONALES
CONTEOS = ["DEROG", "DELINQ", "NINQ", "CLNO"]          # variables enteras: tras variarlas se redondean


def clave(nombre):
    """'Light GBM (original)' -> 'original'. Sirve de sufijo para las columnas de puntajes."""
    return nombre.split("(")[-1].strip(") ").lower()


def a_valores(registro):
    """Fila cruda (CSV) -> diccionario del formulario (dato faltante = None)."""
    return {k: (None if pd.isna(registro[k]) else registro[k]) for k in VARIABLES}


def puntuar(modelo, crudo):
    """Puntaje de riesgo de cada fila cruda, por el MISMO camino que el simulador (construir_fila -> modelo)."""
    filas = [E.construir_fila(a_valores(r)) for _, r in crudo.iterrows()]
    return modelo.predict_proba(P.alinear(modelo, pd.concat(filas, ignore_index=True)))[:, 1]


def perturbar(crudo, nivel, rng):
    """
    Copia 'muy similar' de las solicitudes: cada dato numérico se multiplica por (1 + nivel * N(0,1)),
    es decir, varía de forma relativa (nivel 0.10 = alrededor de ±10 %). Lo que faltaba sigue faltando,
    los conteos se redondean, nada baja de 0 y las categorías (REASON, JOB) no cambian.
    """
    out = crudo.copy()
    for c in NUMERICAS:
        x = out[c].astype(float)
        y = (x * (1 + nivel * rng.standard_normal(len(out)))).clip(lower=0)
        if c in CONTEOS:
            y = y.round()
        out[c] = y.where(x.notna(), np.nan)
    return out


def metricas(y, puntaje, umbral):
    """Aciertos, morosos detectados, buenos rechazados por error y AUC (si hay ambas clases)."""
    y, pred = np.asarray(y).astype(int), np.asarray(puntaje) >= umbral
    mor, bue = y == 1, y == 0
    return {
        "Aciertos (%)": 100 * float((pred == mor).mean()),
        "Morosos detectados (%)": 100 * float(pred[mor].mean()) if mor.any() else float("nan"),
        "Buenos rechazados por error (%)": 100 * float(pred[bue].mean()) if bue.any() else float("nan"),
        "AUC": float(roc_auc_score(y, puntaje)) if mor.any() and bue.any() else float("nan"),
    }

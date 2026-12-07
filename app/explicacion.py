"""
PASO 3 · Explicación SHAP de una solicitud (sin Streamlit, para poder probarlo aparte).

Cómo se lee: SHAP reparte la diferencia entre el valor base (el puntaje «promedio» del modelo) y el
puntaje de ESTE solicitante entre las variables. Cada barra suma (sube el riesgo) o resta (lo baja).
Está en escala de log-odds, la escala interna del modelo: puntaje = 1 / (1 + e^-(base + suma de barras)).
"""
import numpy as np
import pandas as pd

from prediccion import alinear


def etiqueta(nombre):
    """Nombre legible: `DEBTINC_FALTANTE` -> `DEBTINC no disponible`."""
    return f"{nombre[:-9]} no disponible" if nombre.endswith("_FALTANTE") else nombre


def crear_explicador(modelo):
    """TreeExplainer sobre el último paso del Pipeline (el modelo de árboles). `shap` se importa aquí
    para que el resto de la app funcione aunque shap no esté instalado."""
    import shap
    return shap.TreeExplainer(modelo[-1])


def explicar(modelo, explicador, fila):
    """
    Calcula la explicación SHAP de UNA fila (la misma que usa `evaluar`).
    Se aplica `modelo[:-1]` (codificar + imputar) para que SHAP vea lo que ve el modelo de árboles.
    """
    X = modelo[:-1].transform(alinear(modelo, fila))
    exp = explicador(X)
    vals, base = np.asarray(exp.values), np.asarray(exp.base_values)
    if vals.ndim == 3:                      # algunos modelos devuelven una capa por clase: usamos BAD = 1
        vals = vals[:, :, 1]
        base = base[:, 1] if base.ndim == 2 else base
    v, b = vals[0], float(np.ravel(base)[0])
    return {
        "nombres": [etiqueta(c) for c in X.columns],
        "shap": v,
        "base": b,
        "datos": X.iloc[0].to_numpy(dtype=float),
        "puntaje_reconstruido": float(1.0 / (1.0 + np.exp(-(b + v.sum())))),
    }


def figura_waterfall(res, max_display=10):
    """Gráfico waterfall (cascada) de la solicitud. Devuelve la figura de matplotlib."""
    import matplotlib.pyplot as plt
    import shap
    plt.close("all")
    exp = shap.Explanation(values=res["shap"], base_values=res["base"], data=res["datos"],
                           feature_names=res["nombres"])
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    return plt.gcf()


def tabla_factores(res, k=5):
    """Devuelve (suben, bajan): los k factores que más suben y los k que más bajan el riesgo."""
    t = pd.DataFrame({"Factor": res["nombres"], "Valor": res["datos"], "Impacto (log-odds)": res["shap"]})
    t = t[t["Impacto (log-odds)"] != 0]
    suben = t[t["Impacto (log-odds)"] > 0].nlargest(k, "Impacto (log-odds)").reset_index(drop=True)
    bajan = t[t["Impacto (log-odds)"] < 0].nsmallest(k, "Impacto (log-odds)").reset_index(drop=True)
    return suben, bajan

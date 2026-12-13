"""
PASO 3 · Explicación SHAP de una solicitud (sin Streamlit, para poder probarlo aparte).

Cómo se lee: SHAP reparte la diferencia entre el valor base (el puntaje «promedio» del modelo) y el
puntaje de ESTE solicitante entre las variables. Cada barra suma (sube el riesgo) o resta (lo baja).
La escala es log-odds para regresión logística y boosting, y la salida directa para Random Forest.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from prediccion import alinear


def etiqueta(nombre):
    """Nombre legible: `DEBTINC_FALTANTE` -> `DEBTINC no disponible`."""
    return f"{nombre[:-9]} no disponible" if nombre.endswith("_FALTANTE") else nombre


def crear_explicador(modelo):
    """Crea un explicador SHAP adecuado para el estimador final del Pipeline."""
    import shap
    estimador = modelo[-1]
    if isinstance(estimador, LogisticRegression):
        fondo = np.zeros((1, estimador.coef_.shape[1]))
        return shap.LinearExplainer(estimador, fondo)
    return shap.TreeExplainer(estimador)


def explicar(modelo, explicador, fila):
    """
    Calcula la explicación SHAP de UNA fila (la misma que usa `evaluar`).
    Se aplica todo el preprocesamiento del Pipeline antes de calcular los valores SHAP.
    """
    X_transformado = modelo[:-1].transform(alinear(modelo, fila))
    if isinstance(X_transformado, pd.DataFrame):
        X = X_transformado
    else:
        nombres = modelo[:-1].get_feature_names_out()
        X = pd.DataFrame(X_transformado, columns=nombres)
    exp = explicador(X)
    vals, base = np.asarray(exp.values), np.asarray(exp.base_values)
    salida_por_clase = vals.ndim == 3
    if salida_por_clase:                    # algunos clasificadores devuelven una capa por clase
        vals = vals[:, :, 1]
        base = base[:, 1] if base.ndim == 2 else base
    v, b = vals[0], float(np.ravel(base)[0])
    salida = b + v.sum()
    escala = "salida del modelo" if salida_por_clase else "log-odds"
    return {
        "nombres": [etiqueta(c) for c in X.columns],
        "shap": v,
        "base": b,
        "datos": X.iloc[0].to_numpy(dtype=float),
        "escala": escala,
        "puntaje_reconstruido": float(salida if salida_por_clase else 1.0 / (1.0 + np.exp(-salida))),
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
    impacto = f"Impacto ({res['escala']})"
    t = pd.DataFrame({"Factor": res["nombres"], "Valor": res["datos"], impacto: res["shap"]})
    t = t[t[impacto] != 0]
    suben = t[t[impacto] > 0].nlargest(k, impacto).reset_index(drop=True)
    bajan = t[t[impacto] < 0].nsmallest(k, impacto).reset_index(drop=True)
    return suben, bajan

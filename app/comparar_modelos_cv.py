"""Compara los 6 modelos con validación cruzada para elegir el modelo final.

Uso (desde la raíz del repo, con el .venv activo):
    python app/comparar_modelos_cv.py                  # los 6 modelos, 5 folds x 3 repeticiones
    python app/comparar_modelos_cv.py "Light GBM (original)" "Light GBM (regularizado)"   # solo algunos
    python app/comparar_modelos_cv.py --rapido         # 5 folds x 1 repetición (más rápido)

Por qué así:
- La CV se hace SOLO con el 80 % de entrenamiento (el mismo split de exportar_modelo.py). El 20 % de
  test no se toca: así elegir el modelo no "contamina" la prueba final.
- Cada fold usa el mismo Pipeline que se exportará (codificación one-hot -> modelo) y se reajusta desde cero.
- Todos los modelos ven exactamente los mismos folds, por lo que se pueden comparar de forma pareada.
- Con un solo split de ~1100 filas el AUC varía ±0.01 según la semilla; la CV promedia ese ruido.

Salida: tabla en pantalla y models/comparacion_cv.csv
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import exportar_modelo as X

warnings.filterwarnings("ignore", category=UserWarning)
UMBRAL = 0.5          # mismo umbral por defecto que usa el simulador (pendiente de decidir)
RUTA_SALIDA = "models/comparacion_cv.csv"


def pipeline(modelo):
    codificar = ColumnTransformer(
        [("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first"), X.CATEGORICAS)],
        remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([("codificar", codificar), ("modelo", modelo)])


def evaluar(modelos, X_tr, y_tr, repeticiones):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeticiones, random_state=X.SEMILLA)
    folds = list(cv.split(X_tr, y_tr))
    filas = {}
    for nombre, crear in modelos.items():
        t0 = time.time()
        res = []
        for tr, va in folds:
            p = pipeline(crear()).fit(X_tr.iloc[tr], y_tr.iloc[tr])
            prob_va = p.predict_proba(X_tr.iloc[va])[:, 1]
            prob_tr = p.predict_proba(X_tr.iloc[tr])[:, 1]
            pred = (prob_va >= UMBRAL).astype(int)
            fpr, tpr, _ = roc_curve(y_tr.iloc[va], prob_va)
            auc_va, auc_tr = roc_auc_score(y_tr.iloc[va], prob_va), roc_auc_score(y_tr.iloc[tr], prob_tr)
            res.append({"auc": auc_va, "brecha": auc_tr - auc_va, "ks": (tpr - fpr).max(),
                        "recall": recall_score(y_tr.iloc[va], pred),
                        "precision": precision_score(y_tr.iloc[va], pred, zero_division=0),
                        "rechazo": pred.mean()})
        filas[nombre] = pd.DataFrame(res)
        print(f"  {nombre:30s} AUC {filas[nombre].auc.mean():.3f}  ({time.time() - t0:.0f} s)", flush=True)
    return filas


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    repeticiones = 1 if "--rapido" in sys.argv else 3
    todos = X.construir_modelos()
    elegidos = {n: todos[n] for n in (args or todos)} if all(a in todos for a in args) else None
    if elegidos is None:
        raise SystemExit(f"Nombre desconocido. Opciones: {list(todos)}")

    y, Xd = X.cargar_datos()
    X_tr, X_te, y_tr, y_te = train_test_split(Xd, y, test_size=X.TEST_SIZE, stratify=y,
                                              random_state=X.SEMILLA, shuffle=True)
    print(f"CV 5 folds x {repeticiones} sobre {len(X_tr)} filas de entrenamiento "
          f"(el test de {len(X_te)} filas no se usa)\n")
    filas = evaluar(elegidos, X_tr, y_tr, repeticiones)

    tabla = pd.DataFrame({
        n: {"AUC medio": d.auc.mean(), "AUC desv.": d.auc.std(), "Brecha train-val": d.brecha.mean(),
            "KS medio": d.ks.mean(), f"Recall@{UMBRAL}": d.recall.mean(),
            f"Precisión@{UMBRAL}": d.precision.mean(), f"Rechazo@{UMBRAL}": d.rechazo.mean()}
        for n, d in filas.items()}).T.sort_values("AUC medio", ascending=False)
    print("\n=== Resultados de validación cruzada (ordenados por AUC medio) ===")
    print(tabla.round(3).to_string())
    try:
        tabla.round(4).to_csv(RUTA_SALIDA)
        print(f"\nGuardado: {RUTA_SALIDA}")
    except OSError as e:
        print(f"\n(No se pudo guardar el CSV: {e})")

    mejor = tabla.index[0]
    print(f"\nMejor AUC medio: {mejor}")
    for n in tabla.index[1:]:
        dif = filas[mejor].auc.values - filas[n].auc.values       # mismos folds -> comparación pareada
        ee = dif.std(ddof=1) / np.sqrt(len(dif))
        veredicto = "diferencia clara" if dif.mean() > 2 * ee else "empate práctico (diferencia dentro del ruido)"
        print(f"  {mejor} vs {n}: +{dif.mean():.3f} AUC (± {2 * ee:.3f}) -> {veredicto}")
    print("\nCómo decidir: elige el de mayor AUC medio; si hay empate práctico, prefiere el más simple o con "
          "menor brecha train-val. Luego:  python app/exportar_modelo.py \"<nombre elegido>\"")


if __name__ == "__main__":
    main()

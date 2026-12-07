"""
PASO 2a · Exportar el modelo final para el simulador.

Ejecutar desde la RAÍZ del repo (con la carpeta `models/` ya creada):
    python app/exportar_modelo.py                         # usa "Light GBM (regularizado)"
    python app/exportar_modelo.py "CatBoost (regularizado)"

Por qué existe este script
--------------------------
Los modelos del notebook `modelo-regresión.ipynb` solo existen en memoria mientras el notebook
corre: no hay ningún .joblib/.pkl guardado en el repo (y es un entregable obligatorio). Además el
preprocesado está en pasos sueltos (codificador, imputador, modelo), y el simulador necesita todo
junto. Este script NO modifica los notebooks: repite exactamente sus pasos (mismos datos, misma
semilla 865, mismo split 80/20, mismos hiperparámetros) y guarda UN solo Pipeline:

    codificar (one-hot REASON/JOB) -> imputar DEBTINC (mediana de train) -> modelo

Antes de guardar comprueba que sus probabilidades en test son IGUALES a las del procedimiento
paso a paso del notebook. Si no coinciden, se detiene y no guarda nada.

Los árboles no necesitan escalado, por eso el Pipeline no lo incluye (igual que el notebook).
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEMILLA = 865                       # la misma de los notebooks
RUTA_DATOS = "outputs/hmeq_limpio.parquet"
RUTA_MODELO = "models/modelo_final.joblib"
RUTA_META = "models/modelo_final_meta.json"
CATEGORICAS = ["REASON", "JOB"]
NOMBRE_POR_DEFECTO = "Light GBM (regularizado)"


def construir_modelos():
    """Mismos hiperparámetros que las secciones 6 y 6.2 del notebook de modelos."""
    from catboost import CatBoostClassifier   # se importan aquí para pedir solo lo que se usa
    from lightgbm import LGBMClassifier
    return {
        "Random Forest (original)": lambda: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEMILLA, n_jobs=-1),
        "Light GBM (original)": lambda: LGBMClassifier(
            n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=SEMILLA, verbosity=-1),
        "CatBoost (original)": lambda: CatBoostClassifier(
            iterations=300, learning_rate=0.05, depth=6, auto_class_weights="Balanced",
            random_seed=SEMILLA, verbose=False),
        "Random Forest (regularizado)": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=15, max_features="sqrt",
            class_weight="balanced", random_state=SEMILLA, n_jobs=-1),
        "Light GBM (regularizado)": lambda: LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5, num_leaves=15, min_child_samples=30,
            reg_lambda=2.0, class_weight="balanced", random_state=SEMILLA, verbosity=-1),
        "CatBoost (regularizado)": lambda: CatBoostClassifier(
            iterations=300, learning_rate=0.05, depth=4, l2_leaf_reg=10.0, auto_class_weights="Balanced",
            random_seed=SEMILLA, verbose=False),
    }


def cargar_parquet():
    base = pd.read_parquet(RUTA_DATOS).set_index("ID_FILA")
    return base["BAD"].astype("int8"), base.drop(columns=["BAD"]).copy()


def metricas(y, prob):
    fpr, tpr, _ = roc_curve(y, prob)
    auc = roc_auc_score(y, prob)
    return {"auc": float(auc), "gini": float(2 * auc - 1), "ks": float((tpr - fpr).max())}


def exportar(nombre, modelos, cargar=cargar_parquet):
    if nombre not in modelos:
        raise SystemExit(f"Modelo desconocido: {nombre!r}. Opciones: {list(modelos)}")
    y, X = cargar()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEMILLA, shuffle=True)

    # --- Procedimiento del notebook, paso a paso (referencia para comprobar equivalencia) ---------
    pre = ColumnTransformer([("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first"),
                              CATEGORICAS)], remainder="passthrough",
                            verbose_feature_names_out=False).set_output(transform="pandas")
    A, B = pre.fit_transform(X_tr), pre.transform(X_te)
    imp = SimpleImputer(strategy="median")
    A[["DEBTINC"]] = imp.fit_transform(A[["DEBTINC"]])
    B[["DEBTINC"]] = imp.transform(B[["DEBTINC"]])
    referencia = modelos[nombre]().fit(A, y_tr)
    prob_ref = referencia.predict_proba(B)[:, 1]

    # --- Pipeline único que se guardará ---------------------------------------------------------
    # SimpleImputer sobre toda la tabla: solo DEBTINC tiene nulos, el resto queda igual y el
    # orden de columnas es el mismo que en el notebook.
    pipeline = Pipeline([
        ("codificar", ColumnTransformer([("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore",
                                                               drop="first"), CATEGORICAS)],
                                        remainder="passthrough", verbose_feature_names_out=False
                                        ).set_output(transform="pandas")),
        ("imputar", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("modelo", modelos[nombre]()),
    ])
    pipeline.fit(X_tr, y_tr)
    prob_pipe = pipeline.predict_proba(X_te)[:, 1]

    if not np.allclose(prob_ref, prob_pipe, atol=1e-9):
        raise SystemExit("El Pipeline NO reproduce las probabilidades del procedimiento del notebook. No se guarda.")
    print(f"Comprobación OK: el Pipeline reproduce al notebook en las {len(X_te)} filas de test.")

    m_te, m_tr = metricas(y_te, prob_pipe), metricas(y_tr, pipeline.predict_proba(X_tr)[:, 1])
    meta = {
        "modelo": nombre, "semilla": SEMILLA, "datos": RUTA_DATOS,
        "filas_train": int(len(X_tr)), "filas_test": int(len(X_te)),
        "columnas_entrada": list(pipeline.feature_names_in_),
        "columnas_modelo": list(pipeline[:-1].get_feature_names_out()),
        "metricas_test": m_te, "metricas_train": m_tr,
        "umbral": 0.5,   # PENDIENTE: el equipo debe decidirlo (ver DOCUMENTACION.md)
        "versiones": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                      "pandas": pd.__version__, "numpy": np.__version__},
    }
    for lib in ("lightgbm", "catboost", "shap"):
        try:
            meta["versiones"][lib] = __import__(lib).__version__
        except ImportError:
            pass
    joblib.dump(pipeline, RUTA_MODELO)
    with open(RUTA_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Guardado: {RUTA_MODELO} y {RUTA_META}")
    print(f"AUC test {m_te['auc']:.3f} | Gini {m_te['gini']:.3f} | KS {m_te['ks']:.3f} (AUC train {m_tr['auc']:.3f})")
    return pipeline, meta


if __name__ == "__main__":
    exportar(sys.argv[1] if len(sys.argv) > 1 else NOMBRE_POR_DEFECTO, construir_modelos())

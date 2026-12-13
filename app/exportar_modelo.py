"""
NOTA (13-dic): los modelos que usa la app ahora los exporta la última sección del notebook
`notebooks/modelo-regresión.ipynb`. Este script queda como verificación independiente (repite el mismo
procedimiento fuera del notebook) y como fuente de constantes y `cargar_datos` para casos.py y comparar_modelos_cv.py.
No hace falta ejecutarlo para que la app funcione.

PASO 2a · Exportar el modelo final para el simulador.

Ejecutar desde la RAÍZ del repo (con la carpeta `models/` ya creada):
    python app/exportar_modelo.py                         # solo el modelo final ("Light GBM (original)")
    python app/exportar_modelo.py --ambos                 # final + el regularizado, para compararlos en la app
    python app/exportar_modelo.py "CatBoost (regularizado)"

Por qué existe este script
--------------------------
Los modelos del notebook `modelo-regresión.ipynb` solo existen en memoria mientras el notebook
corre: no hay ningún .joblib/.pkl guardado en el repo (y es un entregable obligatorio). Además el
preprocesado está en pasos sueltos (codificador, imputador, modelo), y el simulador necesita todo
junto. Este script NO modifica los notebooks: repite exactamente sus pasos (mismos datos, misma
semilla 865, mismo split 80/20, mismos hiperparámetros) y guarda UN solo Pipeline:

    codificar (one-hot REASON/JOB) -> modelo

DECISIÓN DEL EQUIPO (8-dic): se EXCLUYEN `DEBTINC` y su bandera `DEBTINC_FALTANTE` (ver COLUMNAS_EXCLUIDAS).
Era la única columna con nulos, por eso el Pipeline ya no necesita imputador. La partición es 80/20.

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
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEMILLA = 865                       # DEBE ser igual a `semilla` del notebook de modelos (confirmar antes de exportar)
TEST_SIZE = 0.20                    # DEBE ser igual al `test_size` del notebook (decisión del equipo: 20 %)
COLUMNAS_EXCLUIDAS = ["DEBTINC", "DEBTINC_FALTANTE"]   # decisión del equipo: el modelo no usa DEBTINC
RUTA_DATOS = "outputs/hmeq_limpio.parquet"
RUTA_MODELO = "models/modelo_final.joblib"
RUTA_META = "models/modelo_final_meta.json"
CATEGORICAS = ["REASON", "JOB"]
NOMBRE_POR_DEFECTO = "Light GBM (original)"   # elegido por CV el 8-dic (AUC CV 0.955 vs 0.920 del regularizado)
NOMBRE_COMPARADO = "Light GBM (regularizado)" # segundo modelo que la app muestra al lado (pedido del grupo)
RUTA_MODELO_COMPARADO = "models/modelo_regularizado.joblib"
RUTA_META_COMPARADO = "models/modelo_regularizado_meta.json"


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


def cargar_datos(cargar=None):
    """Datos del modelo: la matriz limpia SIN las columnas excluidas. Lo usan también casos.py y las pruebas."""
    y, X = (cargar or cargar_parquet)()
    return y, X.drop(columns=COLUMNAS_EXCLUIDAS)


def metricas(y, prob):
    fpr, tpr, _ = roc_curve(y, prob)
    auc = roc_auc_score(y, prob)
    return {"auc": float(auc), "gini": float(2 * auc - 1), "ks": float((tpr - fpr).max())}


def exportar(nombre, modelos, cargar=None, ruta_modelo=RUTA_MODELO, ruta_meta=RUTA_META):
    if nombre not in modelos:
        raise SystemExit(f"Modelo desconocido: {nombre!r}. Opciones: {list(modelos)}")
    y, X = cargar_datos(cargar)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEMILLA, shuffle=True)

    # --- Procedimiento del notebook, paso a paso (referencia para comprobar equivalencia) ---------
    pre = ColumnTransformer([("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first"),
                              CATEGORICAS)], remainder="passthrough",
                            verbose_feature_names_out=False).set_output(transform="pandas")
    A, B = pre.fit_transform(X_tr), pre.transform(X_te)
    referencia = modelos[nombre]().fit(A, y_tr)
    prob_ref = referencia.predict_proba(B)[:, 1]

    # --- Pipeline único que se guardará ---------------------------------------------------------
    # Sin imputador: tras excluir DEBTINC no queda ninguna columna con nulos.
    pipeline = Pipeline([
        ("codificar", ColumnTransformer([("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore",
                                                               drop="first"), CATEGORICAS)],
                                        remainder="passthrough", verbose_feature_names_out=False
                                        ).set_output(transform="pandas")),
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
        "filas_train": int(len(X_tr)), "filas_test": int(len(X_te)), "test_size": TEST_SIZE,
        "columnas_excluidas": COLUMNAS_EXCLUIDAS,
        "columnas_entrada": list(pipeline.feature_names_in_),
        "columnas_modelo": list(pipeline[:-1].get_feature_names_out()),
        "metricas_test": m_te, "metricas_train": m_tr,
        "umbral": 0.5,   # decisión 8-dic: se mantiene 0.5 (recall 0.83, precisión 0.91, rechaza 18 % en test)
        "versiones": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                      "pandas": pd.__version__, "numpy": np.__version__},
    }
    for lib in ("lightgbm", "catboost", "shap"):
        try:
            meta["versiones"][lib] = __import__(lib).__version__
        except ImportError:
            pass
    joblib.dump(pipeline, ruta_modelo)
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[{nombre}] Guardado: {ruta_modelo} y {ruta_meta}")
    print(f"AUC test {m_te['auc']:.3f} | Gini {m_te['gini']:.3f} | KS {m_te['ks']:.3f} (AUC train {m_tr['auc']:.3f})")
    return pipeline, meta


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    todos = construir_modelos()
    exportar(args[0] if args else NOMBRE_POR_DEFECTO, todos)
    if "--ambos" in sys.argv:
        exportar(NOMBRE_COMPARADO, todos, ruta_modelo=RUTA_MODELO_COMPARADO, ruta_meta=RUTA_META_COMPARADO)

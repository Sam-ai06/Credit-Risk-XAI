"""Exporta los estimadores ya entrenados en modelo-regresión.ipynb."""
import json
import sys
from importlib import import_module
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted

SEMILLA = 865
TEST_SIZE = 0.20
RUTA_DATOS = "outputs/hmeq_limpio.parquet"
RUTA_MODELOS = Path("models")
RUTA_MANIFIESTO = "modelos_disponibles.json"
NOMBRE_POR_DEFECTO = "Light GBM (regularizado)"


def cargar_parquet():
    base = pd.read_parquet(RUTA_DATOS).set_index("ID_FILA")
    return base["BAD"].astype("int8"), base.drop(columns=["BAD"]).copy()


def _imputar_debtinc(datos, mediana):
    if not isinstance(datos, pd.DataFrame):
        raise TypeError("El preprocesador debe conservar un DataFrame de pandas.")
    if "DEBTINC" not in datos.columns:
        raise ValueError("El preprocesador no produjo la columna DEBTINC.")
    resultado = datos.copy()
    resultado["DEBTINC"] = resultado["DEBTINC"].fillna(mediana)
    return resultado


def _crear_pipeline(preprocesador, mediana, estimador, escalador, X_train):
    imputador = FunctionTransformer(
        _imputar_debtinc,
        kw_args={"mediana": mediana},
        validate=False,
        feature_names_out="one-to-one",
    ).set_output(transform="pandas")
    imputador.fit(preprocesador.transform(X_train))
    pasos = [
        ("codificar", preprocesador),
        ("imputar_debtinc", imputador),
    ]
    if escalador is not None:
        pasos.append(("escalar", escalador))
    pasos.append(("modelo", estimador))
    pipeline = Pipeline(pasos)

    # Pipeline expone feature_names_in_ desde su primer paso ya ajustado.
    return pipeline


def _probabilidad_bad(pipeline, datos):
    clases = list(pipeline[-1].classes_)
    if 1 not in clases:
        raise ValueError("El estimador entrenado no contiene la clase BAD=1.")
    return pipeline.predict_proba(datos)[:, clases.index(1)]


def _metricas(y, probabilidad):
    fpr, tpr, _ = roc_curve(y, probabilidad)
    auc = roc_auc_score(y, probabilidad)
    return {"auc": float(auc), "gini": float(2 * auc - 1), "ks": float((tpr - fpr).max())}


def _versiones():
    versiones = {
        "python": sys.version.split()[0],
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    for lib in ("lightgbm", "catboost", "shap"):
        try:
            versiones[lib] = getattr(import_module(lib), "__version__", "desconocida")
        except ImportError:
            pass
    return versiones


def _ponderacion_clases(estimador):
    parametros = estimador.get_params(deep=False)
    if parametros.get("class_weight") is not None:
        return {"parametro": "class_weight", "valor": parametros["class_weight"]}
    if parametros.get("auto_class_weights") is not None:
        return {"parametro": "auto_class_weights", "valor": parametros["auto_class_weights"]}
    return None


def exportar_modelos(
    modelos,
    preprocesador,
    imputer,
    X_train,
    X_test,
    y_train,
    y_test,
    semilla=SEMILLA,
    test_size=TEST_SIZE,
    directorio=RUTA_MODELOS,
):
    """Guarda Pipelines con los objetos ya ajustados y valida la equivalencia en test.

    Cada entrada de ``modelos`` contiene ``slug``, ``estimador``,
    ``probabilidades_test`` y, opcionalmente, ``escalador``.
    """
    if not modelos:
        raise ValueError("No se recibieron modelos entrenados para exportar.")
    slugs = [configuracion.get("slug") for configuracion in modelos.values()]
    if any(not isinstance(slug, str) or not slug or Path(slug).name != slug for slug in slugs):
        raise ValueError("Cada modelo requiere un slug de archivo válido.")
    if len(slugs) != len(set(slugs)):
        raise ValueError("Los slugs de modelos deben ser únicos.")

    check_is_fitted(preprocesador)
    check_is_fitted(imputer)
    mediana = float(np.asarray(imputer.statistics_).ravel()[0])
    if not np.isfinite(mediana):
        raise ValueError("La mediana ajustada para DEBTINC no es válida.")

    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    entradas = []
    resultados = {}
    versiones = _versiones()

    for nombre, configuracion in modelos.items():
        estimador = configuracion["estimador"]
        check_is_fitted(estimador)
        escalador = configuracion.get("escalador")
        if escalador is not None:
            check_is_fitted(escalador)
        pipeline = _crear_pipeline(
            preprocesador,
            mediana,
            estimador,
            escalador,
            X_train,
        )
        prob_test = _probabilidad_bad(pipeline, X_test)
        referencia = np.asarray(configuracion["probabilidades_test"])
        if referencia.shape != prob_test.shape or not np.allclose(prob_test, referencia, atol=1e-9):
            raise ValueError(
                f"El Pipeline de {nombre} no reproduce las probabilidades del notebook en test."
            )

        slug = configuracion["slug"]
        archivo_modelo = f"{slug}.joblib"
        archivo_meta = f"{slug}_meta.json"
        metricas_test = _metricas(y_test, prob_test)
        metricas_train = _metricas(y_train, _probabilidad_bad(pipeline, X_train))
        meta = {
            "modelo": nombre,
            "archivo": archivo_modelo,
            "semilla": int(semilla),
            "test_size": float(test_size),
            "datos": RUTA_DATOS,
            "filas_train": int(len(X_train)),
            "filas_test": int(len(X_test)),
            "columnas_entrada": list(pipeline.feature_names_in_),
            "columnas_modelo": list(preprocesador.get_feature_names_out()),
            "metricas_test": metricas_test,
            "metricas_train": metricas_train,
            "ponderacion_clases": _ponderacion_clases(estimador),
            "umbral": 0.5,
            "versiones": versiones,
        }

        joblib.dump(pipeline, directorio / archivo_modelo)
        with (directorio / archivo_meta).open("w", encoding="utf-8") as salida:
            json.dump(meta, salida, ensure_ascii=False, indent=2)
        entradas.append({
            "nombre": nombre,
            "archivo": archivo_modelo,
            "metadatos": archivo_meta,
        })
        resultados[nombre] = (pipeline, meta)
        print(
            f"{nombre}: equivalencia en {len(X_test)} filas de test; "
            f"AUC {metricas_test['auc']:.3f}"
        )

    nombres = [entrada["nombre"] for entrada in entradas]
    manifiesto = {
        "modelo_predeterminado": NOMBRE_POR_DEFECTO if NOMBRE_POR_DEFECTO in nombres else nombres[0],
        "modelos": entradas,
    }
    with (directorio / RUTA_MANIFIESTO).open("w", encoding="utf-8") as salida:
        json.dump(manifiesto, salida, ensure_ascii=False, indent=2)
    print(f"Manifiesto y {len(entradas)} modelos guardados en {directorio}.")
    return resultados


if __name__ == "__main__":
    raise SystemExit(
        "Este módulo ya no entrena modelos. Ejecuta las celdas del notebook y su celda final de exportación."
    )

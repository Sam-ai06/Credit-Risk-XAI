"""
Genera las pruebas que muestra la app para comparar el modelo original con el regularizado.

Ejecutar desde la RAÍZ del repo, DESPUÉS de `python app/exportar_modelo.py --ambos`:
    python app/validar_modelos.py

Escribe:
  - app/datos_validacion.csv : solicitudes reales (todas las de prueba + una muestra de las de entrenamiento)
                               con el puntaje de cada modelo. La app las usa en «Prueba con datos reales».
  - models/validacion.json   : resultados de la pestaña «¿Memoriza o aprende?»:
        1. AUC en entrenamiento, prueba y validación cruzada (si existe models/comparacion_cv.csv).
        2. Prueba de etiquetas mezcladas: se reentrena con los BAD barajados al azar (no hay nada real que
           aprender). Si el modelo llega a AUC alto en entrenamiento pero ~0.5 en prueba, TIENE capacidad de
           memorizar; lo que importa es que con las etiquetas reales sí generaliza.
        3. Robustez: se varían un poco los datos de las solicitudes de prueba y se mide cuánto cae el AUC y
           cuántas decisiones cambian.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import comparar_modelos_cv as C
import exportar_modelo as X
import prediccion as P
import validacion as V

RUTA_CSV_ENTRADA = "input/hmeq.csv"
RUTA_DATOS = "app/datos_validacion.csv"
RUTA_SALIDA = "models/validacion.json"
RUTA_CV = "models/comparacion_cv.csv"
MUESTRA_ENTRENAMIENTO = 1500
NIVELES_RUIDO = [0.0, 0.05, 0.10, 0.20, 0.30]
REPETICIONES_RUIDO = 3
REPETICIONES_MEZCLA = 3


def main():
    t0 = time.time()
    modelos = P.cargar_todos()
    if len(modelos) < 2:
        raise SystemExit("Faltan modelos. Ejecuta primero:  python app/exportar_modelo.py --ambos")
    receta = X.construir_modelos()
    y, Xm = X.cargar_datos()
    X_tr, X_te, y_tr, y_te = train_test_split(Xm, y, test_size=X.TEST_SIZE, stratify=y,
                                              random_state=X.SEMILLA, shuffle=True)
    crudo = pd.read_csv(RUTA_CSV_ENTRADA)                 # el índice del CSV es el ID_FILA original
    ids_tr = X_tr.sample(MUESTRA_ENTRENAMIENTO, random_state=X.SEMILLA).index
    datos = pd.concat([
        crudo.loc[X_te.index, ["BAD"] + V.VARIABLES].assign(CONJUNTO="prueba"),
        crudo.loc[ids_tr, ["BAD"] + V.VARIABLES].assign(CONJUNTO="entrenamiento"),
    ])
    datos.insert(0, "ID_FILA", datos.index.to_numpy())
    datos = datos.reset_index(drop=True)

    try:
        cv = pd.read_csv(RUTA_CV, index_col=0)
    except FileNotFoundError:
        cv = None
        print("(No hay models/comparacion_cv.csv: se omite la validación cruzada. Ejecuta comparar_modelos_cv.py)")

    resultado = {"semilla": X.SEMILLA, "test_size": X.TEST_SIZE, "niveles_ruido": NIVELES_RUIDO, "modelos": {}}
    for nombre, (modelo, meta) in modelos.items():
        print(f"\n== {nombre} ==", flush=True)
        datos[f"puntaje_{V.clave(nombre)}"] = V.puntuar(modelo, datos)
        r = {"umbral": meta["umbral"]}
        r["auc_entrenamiento"] = float(roc_auc_score(y_tr, modelo.predict_proba(P.alinear(modelo, X_tr))[:, 1]))
        r["auc_prueba"] = float(roc_auc_score(y_te, modelo.predict_proba(P.alinear(modelo, X_te))[:, 1]))
        if cv is not None and nombre in cv.index:
            r["auc_cv"], r["auc_cv_desv"] = float(cv.loc[nombre, "AUC medio"]), float(cv.loc[nombre, "AUC desv."])
        print(f"  AUC entrenamiento {r['auc_entrenamiento']:.3f} | prueba {r['auc_prueba']:.3f}", flush=True)

        # 2. Etiquetas mezcladas: no hay señal real, así que solo el que memoriza saca nota en entrenamiento.
        rng = np.random.default_rng(X.SEMILLA)
        mez_tr, mez_te = [], []
        for _ in range(REPETICIONES_MEZCLA):
            y_mez = pd.Series(rng.permutation(y_tr.to_numpy()), index=y_tr.index)
            p = C.pipeline(receta[nombre]()).fit(X_tr, y_mez)
            mez_tr.append(roc_auc_score(y_mez, p.predict_proba(X_tr)[:, 1]))
            mez_te.append(roc_auc_score(y_te, p.predict_proba(X_te)[:, 1]))
        r["mezcladas_auc_entrenamiento"], r["mezcladas_auc_prueba"] = float(np.mean(mez_tr)), float(np.mean(mez_te))
        print(f"  Etiquetas mezcladas: entrenamiento {r['mezcladas_auc_entrenamiento']:.3f} | "
              f"prueba {r['mezcladas_auc_prueba']:.3f}", flush=True)

        # 3. Robustez: datos de prueba ligeramente distintos.
        base = datos[datos["CONJUNTO"] == "prueba"].reset_index(drop=True)
        p_base = base[f"puntaje_{V.clave(nombre)}"].to_numpy()
        auc_r, cambio_r = {}, {}
        for nivel in NIVELES_RUIDO:
            aucs, cambios = [], []
            for rep in range(1 if nivel == 0 else REPETICIONES_RUIDO):
                rng = np.random.default_rng(X.SEMILLA + rep)
                p = p_base if nivel == 0 else V.puntuar(modelo, V.perturbar(base, nivel, rng))
                aucs.append(roc_auc_score(base["BAD"], p))
                cambios.append(100 * float(((p >= meta["umbral"]) != (p_base >= meta["umbral"])).mean()))
            auc_r[str(nivel)], cambio_r[str(nivel)] = float(np.mean(aucs)), float(np.mean(cambios))
            print(f"  Variación ±{nivel:.0%}: AUC {auc_r[str(nivel)]:.3f} | decisiones que cambian "
                  f"{cambio_r[str(nivel)]:.1f} %", flush=True)
        r["ruido_auc"], r["ruido_cambio_decision_pct"] = auc_r, cambio_r
        resultado["modelos"][nombre] = r

    datos.to_csv(RUTA_DATOS, index=False)
    with open(RUTA_SALIDA, "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    print(f"\nGuardado: {RUTA_DATOS} ({len(datos)} solicitudes) y {RUTA_SALIDA}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()

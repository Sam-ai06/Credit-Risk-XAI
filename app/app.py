"""
Simulador de riesgo crediticio · Grupo 2
Ejecutar desde la RAÍZ del repositorio:   streamlit run app/app.py

ESTADO: PASO 4 + comparación de modelos (original vs regularizado), pruebas con datos reales y similares.
Ver app/DOCUMENTACION.md.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from entrada import NO_ESPECIFICADO, OPCIONES, advertencias, construir_fila
from explicacion import crear_explicador, explicar, figura_waterfall, tabla_factores
from prediccion import avisos_version, cargar_todos, evaluar
from validacion import VARIABLES, a_valores, clave, metricas, perturbar, puntuar

st.set_page_config(page_title="Simulador de riesgo crediticio", layout="wide")


@st.cache_resource
def modelos_cargados():
    return cargar_todos()


@st.cache_resource
def explicador_cargado(nombre, _modelo):
    return crear_explicador(_modelo)


@st.cache_data
def datos_validacion():
    """Solicitudes reales con el puntaje de cada modelo (las genera `python app/validar_modelos.py`)."""
    try:
        return pd.read_csv("app/datos_validacion.csv")
    except FileNotFoundError:
        return None


@st.cache_data
def validacion():
    try:
        with open("models/validacion.json", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


@st.cache_data
def casos_demo():
    """Casos reales del conjunto de prueba (los genera `python app/generar_casos_demo.py`)."""
    try:
        return pd.read_csv("app/casos_demo.csv")
    except FileNotFoundError:
        return None


# Tipo de cada campo numérico del formulario: el valor cargado debe coincidir con el del widget.
TIPOS = {"LOAN": int, "MORTDUE": float, "VALUE": float, "YOJ": float, "DEROG": int,
         "DELINQ": int, "CLAGE": float, "NINQ": int, "CLNO": int}


def cargar_caso():
    """Rellena el formulario con un caso real. Se ejecuta ANTES de redibujar los campos (on_click)."""
    casos = casos_demo()
    elegido = st.session_state.get("caso_sel")
    if casos is None or elegido not in set(casos["etiqueta"]):
        return
    r = casos[casos["etiqueta"] == elegido].iloc[0]
    for k, tipo in TIPOS.items():
        if k != "LOAN":
            st.session_state[f"nd_{k}"] = bool(pd.isna(r[k]))
        if not pd.isna(r[k]):
            st.session_state[f"v_{k}"] = tipo(r[k])
    for k, clave in (("REASON", "reason"), ("JOB", "job")):
        st.session_state[clave] = NO_ESPECIFICADO if pd.isna(r[k]) else r[k]
    st.session_state["caso_info"] = (
        f"Caso real cargado: fila {int(r['ID_FILA'])}. En el dataset este solicitante "
        f"{'fue moroso (BAD = 1)' if r['BAD'] == 1 else 'pagó con normalidad (BAD = 0)'}.")


try:
    MODELOS = modelos_cargados()
except Exception as e:  # versiones distintas de las librerías, archivo dañado, etc.
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()
if not MODELOS:
    st.error("No se encontró `models/modelo_final.joblib`. Ejecuta primero `python app/exportar_modelo.py --ambos` "
             "desde la raíz del repositorio y vuelve a abrir el simulador desde esa misma carpeta.")
    st.stop()

NOMBRES = list(MODELOS)
COMPARAR = "Comparar ambos"
opciones = NOMBRES + ([COMPARAR] if len(NOMBRES) > 1 else [])

with st.sidebar:
    st.header("Modelo")
    eleccion = st.radio("Modelo a usar", opciones, key="modelo_sel",
                        help="El primero es el modelo final elegido por validación cruzada.")
    activos = NOMBRES if eleccion == COMPARAR else [eleccion]
    metr = pd.DataFrame({n: {"AUC (prueba)": MODELOS[n][1]["metricas_test"]["auc"],
                             "Gini (prueba)": MODELOS[n][1]["metricas_test"]["gini"],
                             "KS (prueba)": MODELOS[n][1]["metricas_test"]["ks"]} for n in activos})
    st.dataframe(metr.round(3))
    meta0 = MODELOS[NOMBRES[0]][1]
    st.caption(f"Entrenados con {meta0['filas_train']} solicitudes; evaluados con {meta0['filas_test']} "
               "que no vieron al entrenar.")
    for n in activos:
        for a in avisos_version(MODELOS[n][1]):
            st.warning(a)
    casos = casos_demo()
    if casos is not None:
        st.divider()
        st.header("Casos reales")
        st.caption("Solicitudes del conjunto de prueba (el modelo no las vio al entrenar).")
        st.selectbox("Solicitante", ["(ninguno)"] + list(casos["etiqueta"]), key="caso_sel")
        st.button("Cargar en el formulario", on_click=cargar_caso)
        if "caso_info" in st.session_state:
            st.info(st.session_state["caso_info"])

st.title("Simulador de riesgo crediticio")
tab_sim, tab_datos, tab_memoria = st.tabs(["Simulador", "Prueba con datos reales", "¿Memoriza o aprende?"])


def campo_numerico(etiqueta, clave, valor, paso, ayuda, opcional=True):
    """Número con casilla «No disponible». Devuelve None si el dato falta."""
    col_valor, col_nd = st.columns([3, 2])
    faltante = False
    if opcional:
        with col_nd:
            st.write("")  # alinea la casilla con el campo
            faltante = st.checkbox("No disponible", key=f"nd_{clave}")
    with col_valor:
        st.session_state.setdefault(f"v_{clave}", valor)   # valor inicial; así «Cargar caso» puede cambiarlo
        x = st.number_input(etiqueta, min_value=0 if isinstance(valor, int) else 0.0,
                            step=paso, disabled=faltante, key=f"v_{clave}", help=ayuda)
    return None if faltante else x


def mostrar_resultado(nombre, res):
    c1, c2, c3 = st.columns(3)
    c1.metric("Puntaje de riesgo", f"{res['puntaje']:.1%}")
    c2.metric("Umbral de decisión", f"{res['umbral']:.0%}")
    c3.metric("Dictamen", "Riesgo ALTO" if res["riesgo_alto"] else "Riesgo BAJO")
    st.progress(min(max(res["puntaje"], 0.0), 1.0))
    if res["riesgo_alto"]:
        st.error("Se recomienda **rechazar o enviar a revisión manual** esta solicitud.")
    else:
        st.success("**Riesgo bajo**: la solicitud puede aprobarse.")


def mostrar_shap(nombre, res, fila):
    modelo = MODELOS[nombre][0]
    try:
        ex = explicar(modelo, explicador_cargado(nombre, modelo), fila)
    except ImportError:
        st.warning("Falta la librería `shap`. Instálala con `pip install shap` y vuelve a abrir el simulador.")
        return
    if abs(ex["puntaje_reconstruido"] - res["puntaje"]) > 1e-4:
        st.warning("La explicación no cuadra con el puntaje mostrado; no la tomes como válida.")
    st.pyplot(figura_waterfall(ex), clear_figure=True)
    suben, bajan = tabla_factores(ex)
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Factores que más suben el riesgo**")
        st.dataframe(suben, hide_index=True)
    with t2:
        st.markdown("**Factores que más lo bajan**")
        st.dataframe(bajan, hide_index=True)


# ============================== PESTAÑA 1 · SIMULADOR ==============================
with tab_sim:
    st.caption(
        "Ingresa el perfil de un solicitante. Si un dato no se conoce, marca «No disponible»: "
        "el modelo trata la ausencia como información, igual que en el entrenamiento."
    )
    izq, der = st.columns(2)
    with izq:
        st.subheader("Préstamo y propiedad")
        loan = campo_numerico("Monto del préstamo solicitado (LOAN)", "LOAN", 16300, 100,
                              "Obligatorio: en los datos nunca falta.", opcional=False)
        mortdue = campo_numerico("Deuda pendiente de la hipoteca (MORTDUE)", "MORTDUE", 65019.0, 500.0,
                                 "Monto que aún se debe de la hipoteca actual.")
        value = campo_numerico("Valor actual de la propiedad (VALUE)", "VALUE", 89235.0, 500.0,
                               "Si falta, el entrenamiento muestra morosidad muy alta (casi todos eran morosos).")
        reason = st.selectbox("Motivo del préstamo (REASON)", [NO_ESPECIFICADO] + OPCIONES["REASON"], key="reason",
                              help="DebtCon = consolidar deudas; HomeImp = mejoras del hogar.")
        job = st.selectbox("Ocupación (JOB)", [NO_ESPECIFICADO] + OPCIONES["JOB"], key="job")
        yoj = campo_numerico("Años en el trabajo actual (YOJ)", "YOJ", 7.0, 0.5, None)
    with der:
        st.subheader("Historial crediticio")
        derog = campo_numerico("Reportes negativos graves (DEROG)", "DEROG", 0, 1, None)
        delinq = campo_numerico("Líneas de crédito con mora (DELINQ)", "DELINQ", 0, 1, None)
        clage = campo_numerico("Antigüedad de la línea de crédito más antigua, en meses (CLAGE)", "CLAGE", 173.0, 1.0, None)
        ninq = campo_numerico("Consultas de crédito recientes (NINQ)", "NINQ", 1, 1, None)
        clno = campo_numerico("Número de líneas de crédito (CLNO)", "CLNO", 20, 1, None)
        st.caption("El ratio deuda/ingreso (DEBTINC) no se usa en estos modelos: el equipo decidió excluirlo.")

    valores = {
        "LOAN": loan, "MORTDUE": mortdue, "VALUE": value, "REASON": reason, "JOB": job, "YOJ": yoj,
        "DEROG": derog, "DELINQ": delinq, "CLAGE": clage, "NINQ": ninq, "CLNO": clno,
    }
    for aviso in advertencias(valores):
        st.warning(aviso)
    fila = construir_fila(valores)

    st.divider()
    st.subheader("Resultado del modelo" if len(activos) == 1 else "Resultado de cada modelo")
    resultados = {}
    try:
        for n in activos:
            resultados[n] = evaluar(MODELOS[n][0], fila, MODELOS[n][1]["umbral"])
    except ValueError as e:
        st.error(str(e))
        st.stop()
    columnas = st.columns(len(activos))
    for col, n in zip(columnas, activos):
        with col:
            if len(activos) > 1:
                st.markdown(f"#### {n}")
            mostrar_resultado(n, resultados[n])
    if len(activos) > 1:
        p = [resultados[n]["puntaje"] for n in activos]
        mismo = len({resultados[n]["riesgo_alto"] for n in activos}) == 1
        st.info(f"Diferencia de puntaje entre modelos: {abs(p[0] - p[1]):.1%}. "
                + ("Ambos llegan al mismo dictamen." if mismo else "**Los modelos discrepan en el dictamen**: "
                   "caso para revisión manual."))
    st.caption(
        "El puntaje no es una probabilidad calibrada: los modelos se entrenaron con `class_weight='balanced'`, que "
        "eleva los puntajes (en los datos, ~20 % de los solicitantes fueron morosos). Úsalo para ordenar "
        "solicitantes por riesgo y apoyar la decisión, no como la probabilidad real de impago."
    )
    with st.expander("Ver la fila enviada al modelo"):
        st.dataframe(fila.T.rename(columns={0: "valor"}).astype(str))   # mezcla números y texto: se muestra como texto

    st.divider()
    st.subheader("¿Por qué este puntaje? (explicación SHAP)")
    st.caption(
        "Se parte del valor base E[f(x)] (el resultado «promedio» del modelo) y cada barra lo mueve: "
        "**roja = sube el riesgo**, **azul = lo baja**. La escala es log-odds, la interna del modelo. "
        "Los valores mostrados son los que ve el modelo; «X no disponible» indica que el dato faltaba."
    )
    if len(activos) == 1:
        mostrar_shap(activos[0], resultados[activos[0]], fila)
    else:
        for sub, n in zip(st.tabs(activos), activos):
            with sub:
                mostrar_shap(n, resultados[n], fila)


# ============================== PESTAÑA 2 · PRUEBA CON DATOS REALES ==============================
def resumen(df, nombres):
    """Tabla de métricas por modelo sobre las solicitudes de `df`."""
    return pd.DataFrame({n: metricas(df["BAD"], df[f"puntaje_{clave(n)}"], MODELOS[n][1]["umbral"])
                         for n in nombres}).T.round(3)


@st.cache_data
def copias_similares(nombre, id_fila, nivel, n, semilla):
    """Puntajes de `n` copias ligeramente variadas de una solicitud real (para ver si la decisión es estable)."""
    d = datos_validacion()
    base = d[d["ID_FILA"] == id_fila].iloc[[0]]
    copias = pd.concat([base] * n, ignore_index=True)
    copias = perturbar(copias, nivel, np.random.default_rng(semilla))
    return puntuar(MODELOS[nombre][0], copias)


with tab_datos:
    datos = datos_validacion()
    if datos is None or not all(f"puntaje_{clave(n)}" in datos.columns for n in NOMBRES):
        st.info("Aún no se generaron las pruebas. Ejecuta `python app/exportar_modelo.py --ambos` y luego "
                "`python app/validar_modelos.py` desde la raíz del repositorio, y vuelve a abrir la app.")
    else:
        # Comprobación de coherencia: el primer puntaje guardado debe coincidir con el modelo cargado ahora.
        v0 = datos.iloc[[0]]
        for n in NOMBRES:
            if abs(puntuar(MODELOS[n][0], v0)[0] - float(v0[f"puntaje_{clave(n)}"].iloc[0])) > 1e-6:
                st.warning(f"Los puntajes guardados de «{n}» no coinciden con el modelo actual: vuelve a ejecutar "
                           "`python app/validar_modelos.py`.")
        st.subheader("Solicitudes reales del dataset")
        st.caption("Se muestran los puntajes que da cada modelo y se comparan con lo que realmente pasó (BAD).")
        c1, c2, c3 = st.columns([3, 2, 2])
        with c1:
            conjunto = st.radio("Solicitudes de", ["prueba", "entrenamiento"], horizontal=True,
                                format_func=lambda c: "Prueba (el modelo NO las vio)" if c == "prueba"
                                else "Entrenamiento (el modelo SÍ las vio)")
        sub = datos[datos["CONJUNTO"] == conjunto]
        with c2:
            n_muestra = st.slider("Solicitudes en la muestra", 10, min(300, len(sub)), min(100, len(sub)), step=10)
        with c3:
            st.write("")
            st.button("Sacar otra muestra", on_click=lambda: st.session_state.update(
                semilla_muestra=st.session_state.get("semilla_muestra", 0) + 1))
        muestra = sub.sample(n_muestra, random_state=st.session_state.get("semilla_muestra", 0))
        if conjunto == "entrenamiento":
            st.warning("Estas solicitudes se usaron para entrenar. Si un modelo rinde MUCHO mejor aquí que en las de "
                       "prueba, es señal de que memoriza; lo que cuenta es el rendimiento con las de prueba.")

        t1, t2 = st.columns(2)
        with t1:
            st.markdown(f"**En esta muestra ({n_muestra} solicitudes)**")
            st.dataframe(resumen(muestra, NOMBRES))
        with t2:
            st.markdown(f"**En todas las de {conjunto} guardadas ({len(sub)})**")
            st.dataframe(resumen(sub, NOMBRES))

        tabla = pd.DataFrame({"Fila": muestra["ID_FILA"].astype(int),
                              "Realidad": np.where(muestra["BAD"] == 1, "Moroso", "Pagó")})
        for n in NOMBRES:
            p = muestra[f"puntaje_{clave(n)}"]
            alto = p >= MODELOS[n][1]["umbral"]
            tabla[f"Puntaje · {clave(n)}"] = p.round(3)
            tabla[f"Dictamen · {clave(n)}"] = np.where(alto, "Rechazar", "Aprobar")
            tabla[f"¿Acertó? · {clave(n)}"] = np.where(alto == (muestra["BAD"] == 1), "Sí", "No")
        with st.expander("Ver solicitud por solicitud", expanded=False):
            st.dataframe(tabla.reset_index(drop=True), hide_index=True)

        st.divider()
        st.subheader("Solicitudes muy similares a una real")
        st.caption("Se toma una solicitud real de prueba y se generan copias con los datos ligeramente variados "
                   "(cada número cambia al azar en torno a ese porcentaje; lo que faltaba sigue faltando). "
                   "Un modelo que solo memoriza cambiaría de opinión con facilidad; uno que aprendió debería mantenerse estable.")
        prueba = datos[datos["CONJUNTO"] == "prueba"]
        etiquetas = {int(r.ID_FILA): f"Fila {int(r.ID_FILA)} · real: {'moroso' if r.BAD == 1 else 'pagó'}"
                     for r in prueba.itertuples()}
        s1, s2, s3 = st.columns([3, 2, 2])
        with s1:
            fila_id = st.selectbox("Solicitud base", list(etiquetas), format_func=etiquetas.get)
        with s2:
            nivel = st.slider("Variación de los datos", 0, 30, 10, step=5, format="%d %%") / 100
        with s3:
            n_copias = st.select_slider("Copias", options=[50, 100, 200, 500], value=200)
        fig, ax = plt.subplots(figsize=(8, 3))
        colores = ["#2a6f97", "#c1666b"]
        filas_res = {}
        for n, color in zip(NOMBRES, colores):
            pts = copias_similares(n, fila_id, nivel, n_copias, 1)
            umbral = MODELOS[n][1]["umbral"]
            base = float(prueba[prueba["ID_FILA"] == fila_id][f"puntaje_{clave(n)}"].iloc[0])
            ax.hist(pts, bins=np.linspace(0, 1, 26), alpha=0.55, color=color, label=n)
            filas_res[n] = {"Puntaje original": base, "Puntaje mínimo de las copias": float(pts.min()),
                            "Puntaje máximo de las copias": float(pts.max()),
                            "Copias con la misma decisión (%)": 100 * float(((pts >= umbral) == (base >= umbral)).mean())}
        ax.axvline(MODELOS[NOMBRES[0]][1]["umbral"], color="k", ls="--", lw=1)
        ax.set_xlabel("Puntaje de riesgo de las copias (línea punteada = umbral)")
        ax.set_ylabel("Copias")
        ax.legend()
        st.pyplot(fig, clear_figure=True)
        st.dataframe(pd.DataFrame(filas_res).T.round(3))


# ============================== PESTAÑA 3 · ¿MEMORIZA O APRENDE? ==============================
with tab_memoria:
    val = validacion()
    st.subheader("¿El modelo original memoriza los datos?")
    st.markdown(
        "Un modelo **memoriza** cuando acierta lo que ya vio pero falla con solicitudes nuevas. Se revisa con tres pruebas:\n"
        "1. **Rendimiento con solicitudes que no vio** (prueba y validación cruzada): si fuera memoria, caería mucho.\n"
        "2. **Etiquetas mezcladas**: se le dan respuestas al azar. Si puede memorizarlas lo mostrará en entrenamiento, "
        "pero en prueba debe quedar en ~0.5. Sirve para saber cuánta capacidad de memorizar tiene.\n"
        "3. **Datos ligeramente variados**: si cambia mucho de opinión con pequeñas variaciones, no ha aprendido patrones."
    )
    if val is None or not all(n in val["modelos"] for n in NOMBRES):
        st.info("Ejecuta `python app/validar_modelos.py` (después de `exportar_modelo.py --ambos`) para generar estas pruebas.")
    else:
        vm = val["modelos"]
        st.markdown("**1 · Rendimiento (AUC) con solicitudes vistas y no vistas**")
        t = pd.DataFrame({n: {"AUC en entrenamiento (vistas)": vm[n]["auc_entrenamiento"],
                              "AUC en prueba (no vistas)": vm[n]["auc_prueba"],
                              "Brecha": vm[n]["auc_entrenamiento"] - vm[n]["auc_prueba"],
                              "AUC en validación cruzada": vm[n].get("auc_cv", float("nan")),
                              "± desviación": vm[n].get("auc_cv_desv", float("nan"))} for n in NOMBRES}).T
        st.dataframe(t.round(3))
        st.markdown("**2 · Prueba con etiquetas mezcladas (AUC)**")
        t = pd.DataFrame({n: {"Entrenamiento (con respuestas al azar)": vm[n]["mezcladas_auc_entrenamiento"],
                              "Prueba (con respuestas al azar)": vm[n]["mezcladas_auc_prueba"],
                              "Prueba con respuestas reales": vm[n]["auc_prueba"]} for n in NOMBRES}).T
        st.dataframe(t.round(3))
        st.markdown("**3 · Efecto de variar un poco los datos de prueba**")
        niveles = [str(x) for x in val["niveles_ruido"]]
        etiquetas_n = [f"±{float(x):.0%}" for x in niveles]
        g1, g2 = st.columns(2)
        with g1:
            st.caption("AUC en prueba")
            st.line_chart(pd.DataFrame({n: [vm[n]["ruido_auc"][k] for k in niveles] for n in NOMBRES}, index=etiquetas_n))
        with g2:
            st.caption("% de decisiones que cambian respecto a los datos originales")
            st.line_chart(pd.DataFrame({n: [vm[n]["ruido_cambio_decision_pct"][k] for k in niveles]
                                        for n in NOMBRES}, index=etiquetas_n))
        st.markdown("**Lectura de los resultados**")
        for n in NOMBRES:
            x = vm[n]
            brecha = x["auc_entrenamiento"] - x["auc_prueba"]
            aprende = x["auc_prueba"] > 0.8 and brecha < 0.10 and x["mezcladas_auc_prueba"] < 0.6
            st.markdown(
                f"- **{n}**: AUC {x['auc_entrenamiento']:.3f} en entrenamiento y {x['auc_prueba']:.3f} en solicitudes que no vio "
                f"(brecha {brecha:.3f}). Con respuestas al azar saca {x['mezcladas_auc_entrenamiento']:.3f} en "
                f"entrenamiento y {x['mezcladas_auc_prueba']:.3f} en prueba. "
                + ("Puede memorizar datos al azar, pero con las respuestas reales sí generaliza: lo que acierta con "
                   "solicitudes nuevas viene de patrones y no solo de memoria."
                   if aprende else "**Atención:** la brecha o el rendimiento en prueba sugieren sobreajuste; revísalo."))
        k = "0.1" if "0.1" in vm[NOMBRES[0]]["ruido_cambio_decision_pct"] else niveles[1]
        st.markdown("- **Estabilidad** con variaciones de ±" + f"{float(k):.0%}" + " en los datos: " + "; ".join(
            f"{n} cambia {vm[n]['ruido_cambio_decision_pct'][k]:.1f} % de las decisiones (AUC {vm[n]['ruido_auc'][k]:.3f})"
            for n in NOMBRES) + ". Un modelo con más capacidad suele ser algo más sensible; lo que importa es "
            "si esa pérdida compensa su ventaja en AUC.")
        st.caption("Que el AUC de entrenamiento sea más alto que el de prueba es normal en cualquier modelo; lo "
                   "preocupante sería que la prueba y la validación cruzada cayeran mucho. Ninguna prueba demuestra que "
                   "el modelo vaya a rendir igual con datos de otra época o de otro banco: el dataset es uno solo.")

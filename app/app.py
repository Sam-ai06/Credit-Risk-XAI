"""
Simulador de riesgo crediticio · Grupo 2
Ejecutar desde la RAÍZ del repositorio:   streamlit run app/app.py

ESTADO: PASO 4 (formulario + modelo + dictamen + SHAP + casos reales de demostración).
Ver app/DOCUMENTACION.md.
"""
import pandas as pd
import streamlit as st

from entrada import NO_ESPECIFICADO, OPCIONES, advertencias, construir_fila
from explicacion import crear_explicador, explicar, figura_waterfall, tabla_factores
from prediccion import NOMBRE_POR_DEFECTO, avisos_version, cargar, evaluar, listar_modelos

st.set_page_config(page_title="Simulador de riesgo crediticio", layout="wide")


@st.cache_resource
def modelo_cargado(nombre):
    return cargar(nombre)


@st.cache_resource
def explicador_cargado(nombre, _modelo):
    return crear_explicador(_modelo)


@st.cache_data
def casos_demo():
    """Casos reales del conjunto de prueba (los genera `python app/generar_casos_demo.py`)."""
    try:
        return pd.read_csv("app/casos_demo.csv")
    except FileNotFoundError:
        return None


# Tipo de cada campo numérico del formulario: el valor cargado debe coincidir con el del widget.
TIPOS = {"LOAN": int, "MORTDUE": float, "VALUE": float, "YOJ": float, "DEROG": int,
         "DELINQ": int, "CLAGE": float, "NINQ": int, "CLNO": int, "DEBTINC": float}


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
    nombres_modelo = listar_modelos()
except FileNotFoundError:
    st.error("No se encontró `models/modelos_disponibles.json`. Ejecuta el notebook de modelos hasta su última "
             "celda de exportación y vuelve a abrir el simulador desde la raíz del repositorio.")
    st.stop()
if not nombres_modelo:
    st.error("El manifiesto no contiene modelos exportados. Ejecuta la última celda del notebook de modelos.")
    st.stop()

with st.sidebar:
    st.header("Modelo")
    indice_default = (nombres_modelo.index(NOMBRE_POR_DEFECTO)
                      if NOMBRE_POR_DEFECTO in nombres_modelo else 0)
    nombre_modelo = st.selectbox("Modelo para esta predicción", nombres_modelo, index=indice_default)

try:
    modelo, meta = modelo_cargado(nombre_modelo)
except FileNotFoundError as e:
    st.error(f"No se encontró un artefacto requerido para {nombre_modelo}: {e}")
    st.stop()
except Exception as e:  # versiones distintas de las librerías, archivo dañado, etc.
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

with st.sidebar:
    st.write(meta["modelo"])
    m = meta["metricas_test"]
    st.metric("AUC (test)", f"{m['auc']:.3f}")
    st.metric("Gini (test)", f"{m['gini']:.3f}")
    st.metric("KS (test)", f"{m['ks']:.3f}")
    st.caption(f"Entrenado con {meta['filas_train']} solicitudes; evaluado con {meta['filas_test']}.")
    for a in avisos_version(meta):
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
st.caption(
    "Ingresa el perfil de un solicitante. Si un dato no se conoce, marca «No disponible»: "
    "el modelo trata la ausencia como información, igual que en el entrenamiento."
)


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
    debtinc = campo_numerico("Ratio deuda/ingreso, % (DEBTINC)", "DEBTINC", 35.0, 0.5,
                             "Si falta, en el entrenamiento ~62 % eran morosos (frente a ~9 % cuando existe).")

valores = {
    "LOAN": loan, "MORTDUE": mortdue, "VALUE": value, "REASON": reason, "JOB": job, "YOJ": yoj,
    "DEROG": derog, "DELINQ": delinq, "CLAGE": clage, "NINQ": ninq, "CLNO": clno, "DEBTINC": debtinc,
}

for aviso in advertencias(valores):
    st.warning(aviso)

fila = construir_fila(valores)

st.divider()
st.subheader("Resultado del modelo")
try:
    res = evaluar(modelo, fila, meta["umbral"])
except ValueError as e:
    st.error(str(e))
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Puntaje de riesgo", f"{res['puntaje']:.1%}")
c2.metric("Umbral de decisión", f"{res['umbral']:.0%}")
c3.metric("Dictamen", "Riesgo ALTO" if res["riesgo_alto"] else "Riesgo BAJO")
st.progress(min(max(res["puntaje"], 0.0), 1.0))
if res["riesgo_alto"]:
    st.error("El modelo recomienda **rechazar o enviar a revisión manual** esta solicitud.")
else:
    st.success("El modelo indica **riesgo bajo**: la solicitud puede aprobarse.")
st.caption(
    "El puntaje no se ha calibrado como probabilidad real de impago. Úsalo para ordenar solicitudes "
    "por riesgo y apoyar la decisión, no como una probabilidad garantizada."
)
if meta.get("ponderacion_clases"):
    st.caption(
        f"Este modelo usa ponderación de clases ({meta['ponderacion_clases']['parametro']}="
        f"`{meta['ponderacion_clases']['valor']}`), que afecta los puntajes."
    )

with st.expander("Ver la fila enviada al modelo"):
    st.dataframe(fila.T.rename(columns={0: "valor"}))

st.divider()
st.subheader("¿Por qué este puntaje? (explicación SHAP)")
try:
    ex = explicar(modelo, explicador_cargado(nombre_modelo, modelo), fila)
except ImportError:
    st.warning("Falta la librería `shap`. Instálala con `pip install shap` y vuelve a abrir el simulador.")
else:
    if abs(ex["puntaje_reconstruido"] - res["puntaje"]) > 1e-4:
        st.warning("La explicación no cuadra con el puntaje mostrado; no la tomes como válida.")
    st.pyplot(figura_waterfall(ex), clear_figure=True)
    escala = ("log-odds" if ex["escala"] == "log-odds"
              else "escala de salida del modelo")
    st.caption(
        "Se parte del valor base E[f(x)] (el resultado «promedio» del modelo) y cada barra lo mueve: "
        f"**roja = sube el riesgo**, **azul = lo baja**. La escala es {escala}. "
        "Los valores mostrados son los que ve el modelo tras el preprocesamiento; "
        "«X no disponible» indica que el dato faltaba."
    )
    suben, bajan = tabla_factores(ex)
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Factores que más suben el riesgo**")
        st.dataframe(suben, hide_index=True)
    with t2:
        st.markdown("**Factores que más lo bajan**")
        st.dataframe(bajan, hide_index=True)

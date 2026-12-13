"""
Simulador de riesgo crediticio · Grupo 2
Ejecutar desde la RAÍZ del repositorio:   streamlit run app/app.py

Simulador con dos modelos (Light GBM original y regularizado), comparación lado a lado y explicación SHAP.
Los modelos los exporta el notebook `modelo-regresión.ipynb` (ver app/DOCUMENTACION.md).
Ver app/DOCUMENTACION.md.
"""
import pandas as pd
import streamlit as st

from entrada import NO_ESPECIFICADO, OPCIONES, advertencias, construir_fila
from explicacion import crear_explicador, explicar, figura_waterfall, tabla_factores
from prediccion import avisos_version, cargar_todos, evaluar

st.set_page_config(page_title="Simulador de riesgo crediticio", layout="wide")

st.markdown(
    """
    <style>
    .hero {
        padding: 1.4rem 1.6rem;
        margin: 0 0 1.4rem;
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-left: 5px solid #2563eb;
        border-radius: 14px;
        background: linear-gradient(115deg, rgba(37, 99, 235, 0.12), rgba(14, 165, 233, 0.04));
    }
    .hero h1 { margin: 0 0 0.35rem; font-size: 2rem; }
    .hero p { margin: 0; opacity: 0.82; }
    .risk-badge {
        padding: 1rem 1.1rem;
        margin: 0.35rem 0 0.7rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.35rem;
        font-weight: 750;
        line-height: 1.35;
    }
    .risk-badge span { display: block; font-size: 0.78rem; font-weight: 500; }
    .risk-high { color: #991b1b; background: #fee2e2; border: 1px solid #fecaca; }
    .risk-low { color: #166534; background: #dcfce7; border: 1px solid #bbf7d0; }
    @media (prefers-color-scheme: dark) {
        .risk-high { color: #fecaca; background: #451a1a; border-color: #7f1d1d; }
        .risk-low { color: #bbf7d0; background: #153322; border-color: #166534; }
    }
    </style>
    <div class="hero">
        <h1>Simulador de riesgo crediticio</h1>
        <p>Evalúa una solicitud, compara modelos y consulta qué factores influyen en el puntaje.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def modelos_cargados():
    return cargar_todos()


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
except FileNotFoundError:
    st.error("No se encontraron los modelos. Ejecuta la última celda de `notebooks/modelo-regresión.ipynb` (exporta a "
             "`models/`) y abre el simulador desde la raíz del repositorio.")
    st.stop()
except Exception as e:  # versiones distintas de las librerías, archivo dañado, etc.
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

NOMBRES = list(MODELOS)
COMPARAR = "Comparar ambos"
opciones = NOMBRES + ([COMPARAR] if len(NOMBRES) > 1 else [])

with st.sidebar:
    st.markdown("#### Modelo")
    eleccion = st.radio("Modelo a usar", opciones, key="modelo_sel",
                        help="El primero es el modelo final elegido por validación cruzada.")
    activos = NOMBRES if eleccion == COMPARAR else [eleccion]
    with st.container(border=True):
        st.markdown("##### Métricas de prueba")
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
        with st.container(border=True):
            st.markdown("##### Casos reales")
            st.caption("Solicitudes de prueba no vistas durante el entrenamiento.")
            st.selectbox("Solicitante", ["(ninguno)"] + list(casos["etiqueta"]), key="caso_sel")
            st.button("Cargar en el formulario", on_click=cargar_caso)
            if "caso_info" in st.session_state:
                st.info(st.session_state["caso_info"])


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
    riesgo = "ALTO" if res["riesgo_alto"] else "BAJO"
    estilo = "risk-high" if res["riesgo_alto"] else "risk-low"
    c3.markdown(
        f'<div class="risk-badge {estilo}">Riesgo {riesgo}<span>Dictamen del modelo</span></div>',
        unsafe_allow_html=True,
    )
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


# ============================== SIMULADOR ==============================
st.caption(
    "Completa el perfil de la solicitud. Marca «No disponible» cuando desconozcas un dato; "
    "el modelo también considera la ausencia como información."
)
izq, der = st.columns(2)
with izq:
    with st.container(border=True):
        st.subheader("Préstamo y propiedad")
        loan = campo_numerico("Monto del préstamo solicitado (LOAN)", "LOAN", 16300, 100,
                              "Monto solicitado.", opcional=False)
        mortdue = campo_numerico("Deuda pendiente de la hipoteca (MORTDUE)", "MORTDUE", 65019.0, 500.0,
                                 "Saldo pendiente de la hipoteca.")
        value = campo_numerico("Valor actual de la propiedad (VALUE)", "VALUE", 89235.0, 500.0,
                               "Valor estimado de la propiedad.")
        reason = st.selectbox("Motivo del préstamo (REASON)", [NO_ESPECIFICADO] + OPCIONES["REASON"], key="reason",
                              help="DebtCon: consolidar deudas; HomeImp: mejoras del hogar.")
        job = st.selectbox("Ocupación (JOB)", [NO_ESPECIFICADO] + OPCIONES["JOB"], key="job")
        yoj = campo_numerico("Años en el trabajo actual (YOJ)", "YOJ", 7.0, 0.5, None)
with der:
    with st.container(border=True):
        st.subheader("Historial crediticio")
        derog = campo_numerico("Reportes negativos graves (DEROG)", "DEROG", 0, 1, None)
        delinq = campo_numerico("Líneas de crédito con mora (DELINQ)", "DELINQ", 0, 1, None)
        clage = campo_numerico("Antigüedad de la línea de crédito más antigua, en meses (CLAGE)", "CLAGE", 173.0, 1.0, None)
        ninq = campo_numerico("Consultas de crédito recientes (NINQ)", "NINQ", 1, 1, None)
        clno = campo_numerico("Número de líneas de crédito (CLNO)", "CLNO", 20, 1, None)
        st.caption("DEBTINC no se utiliza en estos modelos.")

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
        with st.container(border=True):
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
    with st.container(border=True):
        mostrar_shap(activos[0], resultados[activos[0]], fila)
else:
    for sub, n in zip(st.tabs(activos), activos):
        with sub:
            with st.container(border=True):
                mostrar_shap(n, resultados[n], fila)

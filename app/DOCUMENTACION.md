# Simulador Streamlit · documentación paso a paso

Responsable: simulador (Streamlit). Todo vive en la carpeta `app/`. **No se modifica ningún archivo existente del proyecto** (notebooks, `outputs/`, README).

## Mapa de pasos

| Paso | Qué se hace | Estado |
|---|---|---|
| 1 | Formulario + construcción de la fila de entrada (misma transformación que el entrenamiento) | **Hecho** |
| 2a | Exportar el modelo final a un único Pipeline guardado (`models/modelo_final.joblib`) | **Hecho y ejecutado** (Light GBM regularizado: AUC test 0,962, Gini 0,925, KS 0,809; AUC train 0,985) |
| 2b | Cargar el pipeline en el simulador y mostrar puntaje + dictamen | **Hecho y verificado en el Codespace** |
| 3 | Explicación SHAP del solicitante (gráfico waterfall) | **Hecho y verificado en el Codespace** |
| 4 | Pruebas con casos reales del dataset y manejo de errores | **Hecho** (falta ejecutarlo en el Codespace) |
| 5 | Despliegue (Streamlit Cloud) y README del simulador | Pendiente |

---

## Paso 1 · Formulario y fila de entrada

### Qué se hizo
- `app/entrada.py`: función `construir_fila(valores)` que convierte lo que escribe el analista en **una fila de 24 columnas** igual a la matriz de entrenamiento, y `advertencias(valores)` con avisos para el analista.
- `app/app.py`: formulario con las 12 variables originales. Cada dato opcional tiene la casilla «No disponible».
- `app/probar_entrada.py`: prueba automática de que lo anterior es correcto.
- `app/requirements.txt`: dependencias del simulador.

### Por qué se hizo así
1. **El modelo no se entrenó con el CSV crudo.** Se entrenó con `outputs/hmeq_limpio.parquet`, que tiene imputaciones (VALUE con la media, MORTDUE/YOJ/CLAGE/CLNO con 0, DEROG/DELINQ con 0, NINQ con 1), banderas `*_FALTANTE` y columnas derivadas (`YOJ_MONTHS`, `CLAGE_MAYOR_900_MESES`, `CLAGE_CLNO_REVISAR`). Si el simulador entregara solo los datos tecleados, las columnas no coincidirían con las del entrenamiento y la predicción fallaría o saldría mal. `construir_fila` repite esa transformación para un solicitante.
2. **Los valores de reemplazo son los del entrenamiento** (media de VALUE = 102 783,77; medianas 0 y 1), no se recalculan con el solicitante. Están en un único diccionario `REEMPLAZOS`; si el equipo cambia la política de imputación, se actualiza solo ahí.
3. **Las banderas se calculan antes de imputar**, y las columnas derivadas con el dato original, igual que en el notebook 01.
4. **La casilla «No disponible» es necesaria**, no un detalle: en los datos, cuando falta `VALUE` ~94 % son morosos (y, antes de excluirla, cuando faltaba `DEBTINC` ~62 %). Si el formulario obligara a rellenar todo, el simulador nunca mostraría ese efecto.
5. **Avisos al analista** (no bloquean): (a) si faltan 4 o más de las 8 variables clave, porque el entrenamiento descartó esas filas y el modelo no vio casos así; (b) si un valor sale del rango visto en entrenamiento.
6. **`entrada.py` va separado de `app.py`** para poder probarlo sin abrir Streamlit.

### Cómo instalarlo en el repositorio
1. Copiar la carpeta `app/` a la raíz del repositorio (junto a `notebooks/`, `outputs/`, `input/`).
2. En la terminal del Codespace: `pip install streamlit` (si no está instalado).
3. Verificar la lógica: `python app/probar_entrada.py` debe imprimir `OK: construir_fila reproduce las 5677 filas de entrenamiento (24 columnas)`.
4. Abrir el simulador: `streamlit run app/app.py`. Codespaces abre una notificación para el puerto 8501; pulsar «Open in Browser».

### Qué debe verse
- Dos columnas de campos y, abajo, la tabla «Fila que recibirá el modelo» con 24 filas.
- Al marcar «No disponible» en `VALUE`, el campo se bloquea, `VALUE` aparece con la media de entrenamiento y `VALUE_FALTANTE` pasa a `1`.
- Al marcar «No disponible» en 4 o más de las 7 variables clave (VALUE, CLAGE, NINQ, CLNO, YOJ, DEROG, DELINQ) aparece un aviso amarillo.

### Cosas a tener en cuenta
- `CLNO_FALTANTE` fue siempre 0 en el entrenamiento (tras el filtro de filas, `CLNO` ya no tiene nulos). Si el analista marca `CLNO` como no disponible, el simulador pone la bandera en 1, algo que el modelo nunca vio. El efecto es mínimo, pero si el equipo elimina esa columna (recomendado, es constante) deja de importar.
- Si el equipo también elimina `YOJ_MONTHS` (es `YOJ × 12`) o agrega ratios financieros, **`construir_fila` hay que actualizarlo** para que coincida con las columnas finales del modelo (se hará en el Paso 2 al conocer `feature_names_in_` del pipeline guardado).

### Decisiones pendientes con el equipo (necesarias para el Paso 2)
| Qué | Dónde se define | Qué necesito saber |
|---|---|---|
| Nombre y ruta del modelo guardado | quien guarde el `.joblib` | por ejemplo `models/modelo_final.joblib` |
| ¿El archivo es el `Pipeline` completo (preprocesado + modelo)? | notebook de modelos | si no, el simulador también necesita el codificador, el imputador y el escalador |
| Umbral de decisión (aprobar / rechazar) | equipo | por ejemplo 0,5, o uno que equilibre recall y precisión |
| Columnas finales del modelo | notebook de modelos | si se quitan columnas o se añaden ratios |

---

## Paso 2a · Exportar el modelo (`app/exportar_modelo.py`)

### Qué se encontró
Revisando los notebooks y el repo: **no hay ningún modelo guardado** (ni `.joblib` ni `.pkl`). El modelo de `modelo-regresión.ipynb` existe solo en memoria mientras el notebook corre, y además el preprocesado está en pasos sueltos (`preprocesador`, `imputer`, `modelo`). El simulador necesita todo junto y guardado en disco; el modelo serializado también es un entregable obligatorio.

### Qué se hizo
`exportar_modelo.py` repite los pasos del notebook (mismos datos `outputs/hmeq_limpio.parquet`, semilla 865, split 80/20 estratificado, mismos hiperparámetros de la sección 6 y 6.2) y guarda **un solo Pipeline**:

`codificar (one-hot REASON/JOB)` → `modelo`

También guarda `models/modelo_final_meta.json` con las columnas de entrada, las métricas (AUC, Gini, KS en train y test), el umbral y las versiones de las librerías.

### Por qué así
1. **Un solo objeto** evita que el simulador tenga que reconstruir a mano el preprocesado (fuente típica de errores) y permite calcular SHAP después con `pipeline[:-1].transform(...)` y `pipeline[-1]`.
2. **No se tocan los notebooks.** El script reproduce el procedimiento y, antes de guardar, **comprueba que las probabilidades en test coinciden** con las del procedimiento paso a paso (tolerancia 1e-9). Si no coinciden, se detiene y no guarda nada.
3. **Sin escalado**, igual que el notebook: los modelos de árboles no lo necesitan.
4. **Las versiones se guardan en el JSON** porque un `.joblib` solo se carga de forma fiable con la misma versión de scikit-learn con la que se creó.

### Cómo ejecutarlo (en el Codespace, desde la raíz del repo)
1. `mkdir models`
2. `python app/exportar_modelo.py` (usa «Light GBM (regularizado)»). Para otro modelo, pasa su nombre exacto entre comillas: `python app/exportar_modelo.py "CatBoost (regularizado)"`.
3. Debe imprimir `Comprobación OK: el Pipeline reproduce al notebook...`, `Guardado: models/modelo_final.joblib ...` y las métricas de test.

### Qué se probó
Aquí solo estaba disponible Random Forest (no hay LightGBM, CatBoost ni SHAP). Con «Random Forest (regularizado)» la comprobación de equivalencia pasó, el AUC de test fue 0,938 (igual que en el análisis previo), y el `.joblib` se cargó en un proceso nuevo y predijo correctamente a partir de filas creadas con `construir_fila`. Las columnas de entrada guardadas coinciden con las de `entrada.py` (en su momento 26; hoy 24). Con LightGBM y CatBoost la lógica es la misma, pero **tienes que ejecutarlos tú** en el Codespace.

### Decisiones pendientes con el equipo
| Qué | Nota |
|---|---|
| **Modelo final** | Elegirlo por AUC de **validación cruzada en train**, no por AUC de test. En mi reproducción, el boosting regularizado fue el mejor con poca brecha entre train y test. Confirmen con la tabla de su notebook y cambien el nombre en el comando. |
| **Umbral de decisión** | Está en 0,5 en el JSON como valor provisional. Como los modelos usan `class_weight='balanced'`, 0,5 ya compensa el desbalance, pero el equipo debe decidirlo y justificarlo (¿priorizar recall de morosos o precisión?). No elegirlo mirando el test. |
| **Subir el `.joblib` a GitHub** | Streamlit Cloud lo necesita en el repo. Con árboles pesa pocos MB. No está en `.gitignore`. |
| **Columnas finales** | Si se añaden ratios o se quitan columnas (`YOJ_MONTHS`, `CLNO_FALTANTE`), hay que reentrenar con esas columnas y actualizar `construir_fila`. |

### Una observación importante para la sustentación
Con un perfil casi vacío (solo el monto del préstamo), el modelo da ~68 % de riesgo, porque las banderas de faltante pesan mucho en el modelo. Es coherente con los datos (cuando faltan `DEBTINC` o `VALUE`, la morosidad histórica es muy alta), pero conviene explicarlo: el modelo **no está diciendo que ese solicitante sea malo, sino que perfiles con información faltante fueron muy morosos en este dataset**.

---

## Paso 2b · Cargar el modelo y mostrar el dictamen

### Qué se hizo
- `app/prediccion.py` (sin Streamlit): `cargar()` lee el Pipeline y el JSON; `evaluar()` devuelve el puntaje de riesgo y el dictamen; `alinear()` deja la fila con las columnas exactas del modelo; `avisos_version()` compara versiones de scikit-learn.
- `app/app.py` actualizado: carga el modelo una sola vez (`st.cache_resource`), muestra en la barra lateral el modelo y sus métricas de test, y debajo del formulario el **puntaje de riesgo**, el **umbral**, el **dictamen** (riesgo alto/bajo) y un mensaje de recomendación. La fila de entrada pasó a un desplegable.
- La verificación de este paso (que el modelo carga, que sus columnas coinciden con `entrada.py` y que predice con solicitudes reales) la hace ahora `app/probar_casos.py` (ver Paso 4). El script `probar_modelo.py`, usado al desarrollar este paso, se eliminó por quedar reemplazado.

### Por qué así
1. **`alinear()` usa `modelo.feature_names_in_`.** Así el simulador siempre entrega al modelo exactamente las columnas con las que se entrenó. Si el equipo quita una columna (por ejemplo `YOJ_MONTHS`), sobra en la fila y se descarta sin error; si añade una (por ejemplo ratios), el error dice qué columna falta y que hay que actualizar `entrada.py`. Evita fallos silenciosos.
2. **Se llama «puntaje de riesgo» y no «probabilidad de impago».** Los modelos se entrenaron con `class_weight='balanced'`, que eleva sus puntajes (en los datos ~20 % fueron morosos, pero un perfil casi vacío da ~68 %). El puntaje sirve para ordenar solicitantes por riesgo, no es una probabilidad calibrada. La pantalla lo explica para no inducir a error.
3. **Errores con mensaje claro:** si falta `models/modelo_final.joblib`, la app dice qué comando ejecutar; si el modelo no carga (por ejemplo, otra versión de scikit-learn), lo muestra en vez de romperse.
4. **El umbral viene del JSON** (`meta["umbral"]`, hoy 0,5). Cuando el equipo lo decida, se cambia en un solo sitio y la app lo refleja.
5. **El resultado se actualiza en vivo** al cambiar cualquier campo; no hay botón, para que el analista vea el efecto de cada dato (por ejemplo, marcar `VALUE` como no disponible).

### Cómo instalarlo y probarlo (desde la raíz del repo)
1. Tener `prediccion.py` y `app.py` en `app/`, y el modelo exportado en `models/` (Paso 2a).
2. `python app/probar_casos.py` (ver Paso 4) debe terminar con `OK: pruebas del Paso 4 terminadas.`
3. `streamlit run app/app.py`. Debe verse la barra lateral con el modelo y sus métricas, y el bloque «Resultado del modelo» bajo el formulario.

### Qué debe verse al probar el simulador
- Con los valores por defecto (un perfil típico) el puntaje debe ser bajo.
- Subir `DELINQ` a 5 o más debe subir el puntaje de forma clara.
- Marcar «No disponible» en `VALUE` debe subirlo mucho.

### Cómo interpretar los puntajes
Para evaluar el modelo se usan las métricas del conjunto de **test** (barra lateral) y las solicitudes de prueba de `probar_casos.py`. Las solicitudes que el modelo vio al entrenar darían puntajes mejores de lo que sería con solicitudes nuevas, por eso los casos de demostración salen solo del conjunto de prueba.

---

## Paso 3 · Explicación SHAP de cada decisión

### Qué se hizo
- `app/explicacion.py` (sin Streamlit): `crear_explicador()`, `explicar()`, `figura_waterfall()` y `tabla_factores()`.
- `app/app.py` actualizado: bajo el dictamen aparece «¿Por qué este puntaje?», con el gráfico waterfall del solicitante y dos tablas: los 5 factores que más **suben** el riesgo y los 5 que más lo **bajan**.
- `app/probar_shap.py`: prueba automática; guarda un waterfall de ejemplo en `app/ejemplo_waterfall.png` (útil para las diapositivas).

### Por qué así
1. **`TreeExplainer` sobre el último paso del Pipeline** (`modelo[-1]`) y los datos ya transformados con `modelo[:-1]`. SHAP debe ver exactamente lo que ve el modelo de árboles (columnas codificadas e imputadas), no la fila cruda.
2. **Comprobación interna:** la app reconstruye el puntaje como `1 / (1 + e^-(base + suma de barras))` y lo compara con el puntaje mostrado. Si no coinciden (más de 1e-4) muestra un aviso y no hay que fiarse de la explicación. `probar_shap.py` hace la misma comprobación con 3 solicitudes reales y se detiene si falla.
3. **Escala log-odds:** es la escala interna del modelo, en la que las contribuciones SHAP suman exactamente. Convertir cada barra a probabilidad no es aditivo y daría números engañosos; por eso la pantalla explica cómo leerlo en lugar de forzar porcentajes.
4. **Etiquetas legibles:** `VALUE_FALTANTE` se muestra como «VALUE no disponible». Es un factor que pesa mucho en varios casos, y así el analista lo entiende sin conocer los nombres internos.
5. **`shap` se importa solo al usarlo.** Si no está instalado, el resto del simulador funciona y se muestra un aviso con el comando de instalación.
6. **Manejo de formas:** según el modelo y la versión de SHAP, el resultado puede venir con una capa por clase; el código toma siempre la clase «moroso» (BAD = 1).

### Cómo probarlo (desde la raíz del repo)
1. Copiar `explicacion.py` y `probar_shap.py` a `app/`, y reemplazar `app.py` y `DOCUMENTACION.md`.
2. `python app/probar_shap.py`. Debe imprimir, para cada solicitud, el puntaje, el reconstruido por SHAP (iguales, diferencia ~1e-8 o menor), los factores que suben y bajan, y terminar con `OK: la explicación SHAP es coherente con el modelo.` También crea `app/ejemplo_waterfall.png`.
3. `streamlit run app/app.py` y comprobar que debajo del dictamen aparece el gráfico y las dos tablas, y que cambian al modificar los campos.

### Qué debe verse
- Marcar «No disponible» en `VALUE`: la barra «VALUE no disponible» aparece en rojo, arriba del todo.
- Subir `DELINQ`: la barra de `DELINQ` crece en rojo.
- Un perfil de bajo riesgo (valores por defecto): predominan barras azules.

### Qué no se pudo comprobar fuera del Codespace
En el entorno donde se escribió el código no estaban instaladas `shap` ni LightGBM, así que el cálculo SHAP real y el dibujo del waterfall **solo se verifican ejecutando `probar_shap.py` en el Codespace**. Se probaron aquí el manejo de formas (2D y 3D), la tabla de factores y las etiquetas. Si aparece un error con la versión de `shap`, copiar el mensaje completo y el resultado de `pip show shap lightgbm`.

---

## Paso 4 · Pruebas con solicitudes reales y casos de demostración

### Qué se hizo
- `app/casos.py`: recorre las **1.136 solicitudes del conjunto de prueba** por el mismo camino del analista (datos crudos del CSV → `construir_fila` → modelo) y por el del notebook (matriz limpia → modelo).
- `app/probar_casos.py`: tres pruebas automáticas (ver abajo).
- `app/generar_casos_demo.py`: crea `app/casos_demo.csv` con 6 solicitudes reales **del conjunto de prueba**: un aprobado correcto, un rechazado correcto, un rechazado con datos faltantes, un falso positivo, un falso negativo y un caso límite cerca del umbral.
- `app/app.py`: nueva sección «Casos reales» en la barra lateral. Se elige un caso, se pulsa «Cargar en el formulario» y se rellenan todos los campos (incluidas las casillas «No disponible»). Si `casos_demo.csv` no existe, la sección simplemente no aparece.
- `app/entrada.py`: ahora `LOAN` vacío da un error claro («LOAN (monto del préstamo) es obligatorio») en lugar de un error técnico.
- `app/generar_requirements.py`: escribe `app/requirements.txt` con las versiones exactas instaladas (necesario para el despliegue).

### Por qué así
1. **Probar el camino completo, no solo el modelo.** Que el modelo funcione en el notebook no garantiza que el simulador le pase bien los datos. La prueba 1 exige que ambos caminos den el mismo puntaje en **todas** las filas de prueba (diferencia < 1e-9) y que el AUC por el camino del simulador coincida con el del JSON. Si algo en `entrada.py` se desvía, esta prueba lo detecta.
2. **Casos solo del conjunto de prueba.** Las solicitudes que el modelo usó para entrenar saldrían con puntajes mejores de lo real y darían una demostración engañosa.
3. **Se incluyen los errores del modelo.** Un falso positivo y un falso negativo son honestos y útiles: muestran que SHAP permite entender *por qué* el modelo se equivocó, y los tutores suelen preguntar por ellos.
4. **Casos extremos que no deben romper la app:** solo el monto, valores absurdos, todo en cero, una ocupación nunca vista (el codificador la ignora) y `LOAN` vacío.
5. **Comprobaciones de sentido** con un perfil típico: más mora (`DELINQ`, `DEROG`), `VALUE` no disponible, `CLAGE` muy bajo o `NINQ` alto deben subir el puntaje. No son una garantía matemática (LightGBM no impone monotonía), pero si alguna falla hay que revisarlo antes de la sustentación.
6. **Los valores iniciales de los campos viven en `st.session_state`** (en lugar de `value=`), porque así el botón «Cargar» puede cambiarlos sin que Streamlit muestre avisos.

### Cómo ejecutarlo (desde la raíz del repo)
1. Copiar los archivos nuevos a `app/` y reemplazar `app.py`, `entrada.py` y `DOCUMENTACION.md`.
2. `python app/probar_entrada.py` → debe seguir diciendo `OK: construir_fila reproduce las 5677 filas…`.
3. `python app/probar_casos.py` → la sección 1 debe mostrar `Filas de prueba: 1136`, una diferencia ~1e-16 y un AUC de 0,962. La sección 3 debe decir `OK, sube` en todas las líneas.
4. `python app/generar_casos_demo.py` → imprime los 6 casos y crea `app/casos_demo.csv`.
5. `python app/generar_requirements.py` → fija las versiones.
6. `streamlit run app/app.py` → en la barra lateral aparece «Casos reales».

### Qué debe verse
- Caso 1 (aprobado): puntaje bajo y barras azules en el waterfall.
- Caso 3 (rechazado con datos faltantes): casillas «No disponible» marcadas y las barras de «no disponible» en rojo.
- Casos 4 y 5: el dictamen contradice la realidad indicada en el cuadro azul de la barra lateral.

### Qué se probó aquí
Con un modelo Random Forest como sustituto (LightGBM no estaba disponible), las tres pruebas pasaron y los 6 casos se generaron y son cargables. La pantalla de Streamlit y el botón «Cargar» no pudieron abrirse aquí, así que se verifican en el Codespace.

---

## Archivos de `app/`

| Archivo | Para qué sirve |
|---|---|
| `app.py`, `entrada.py`, `prediccion.py`, `explicacion.py` | El simulador. Sin ellos la app no corre. |
| `exportar_modelo.py` | Regenera `models/modelo_final.joblib` y su JSON. Volver a correrlo si el equipo cambia el modelo final. |
| `casos.py`, `generar_casos_demo.py`, `casos_demo.csv` | Casos reales de demostración. Regenerarlos si cambia el modelo. |
| `probar_entrada.py`, `probar_casos.py`, `probar_shap.py` | Pruebas automáticas (ver Pasos 1, 3 y 4). `probar_shap.py` también genera `ejemplo_waterfall.png` para las diapositivas. |
| `generar_requirements.py`, `requirements.txt` | Versiones exactas de las librerías. `generar_requirements.py` puede borrarse al terminar el despliegue (Paso 5). |
| `DOCUMENTACION.md` | Este documento. |

Orden para regenerar todo tras cambiar el modelo, desde la raíz del repo:
`python app/exportar_modelo.py` → `python app/generar_casos_demo.py` → `python app/probar_entrada.py` → `python app/probar_casos.py` → `python app/probar_shap.py`.


## Actualización 8-dic: se excluye DEBTINC y el test queda en 20 %

**Decisión del equipo:** quitar por completo `DEBTINC` y su bandera `DEBTINC_FALTANTE`, y volver a `test_size = 0.20`.

**Qué cambió en `app/`**
- `entrada.py`: la fila del modelo pasa de 26 a **24 columnas**; el formulario ya no pide DEBTINC; el aviso de datos faltantes usa 7 variables clave.
- `exportar_modelo.py`: constantes `SEMILLA`, `TEST_SIZE = 0.20` y `COLUMNAS_EXCLUIDAS`; el Pipeline ya no lleva imputador (sin DEBTINC no quedan nulos); el JSON guarda `test_size` y `columnas_excluidas`.
- `casos.py`, `app.py`, `probar_casos.py`, `generar_casos_demo.py`, `probar_entrada.py`: sin DEBTINC.

**Por qué:** el equipo prefirió un modelo que no dependa de una variable que a menudo falta. El costo medido en el análisis previo es una baja de AUC (en las pruebas con varias semillas, ~0.02–0.07 según el modelo), así que las métricas nuevas serán menores que 0.962.

**Importante:** `SEMILLA` en `exportar_modelo.py` debe ser igual a la del notebook de Sam, y el notebook debe aplicar el mismo drop y `test_size`; si no, el simulador y el notebook darán métricas distintas. El `.joblib` anterior deja de ser compatible hasta re-exportar.

**Orden para regenerar**
1. `python app/exportar_modelo.py`
2. `python app/generar_casos_demo.py`
3. `python app/probar_entrada.py`
4. `python app/probar_casos.py`
5. `python app/probar_shap.py`
6. `streamlit run app/app.py`


## Decisión 8-dic (noche): modelo final y umbral

**Modelo final: Light GBM (original).** Se eligió con `app/comparar_modelos_cv.py` (validación cruzada 5 folds x 3 repeticiones, solo sobre el 80 % de entrenamiento; el test no se usó para elegir).

| Modelo | AUC CV | Desv. | Brecha train-val |
|---|---|---|---|
| Light GBM (original) | 0.955 | 0.008 | 0.045 |
| CatBoost (original) | 0.943 | 0.008 | 0.051 |
| Random Forest (original) | 0.935 | 0.009 | 0.061 |
| Light GBM (regularizado) | 0.920 | 0.010 | 0.061 |
| CatBoost (regularizado) | 0.907 | 0.009 | 0.046 |
| Random Forest (regularizado) | 0.883 | 0.011 | 0.054 |

Resultado en test (una sola vez): AUC 0.960, Gini 0.919, KS 0.842. La versión regularizada perdió 0.035 de AUC sin reducir la brecha, por eso no se usa.

**Umbral: 0.5.** Con él, en test: recall 0.832, precisión 0.913, se rechaza el 18.1 % de las solicitudes (la tasa real de morosos es 19.9 %). El modelo se entrenó con `class_weight='balanced'`, así que 0.5 ya es un punto razonable; mover el umbral sería una decisión de negocio (cuántos morosos se acepta dejar pasar).

**Limitaciones a declarar:** (1) el modelo aprende mucho de la ausencia de datos (`VALUE_FALTANTE`, etc.), cierto en este dataset pero quizá no en otros; (2) el puntaje no es una probabilidad calibrada; (3) con un perfil con solo el monto el puntaje es ~0.37, es decir, quedaría aprobado con aviso de datos faltantes.


## 13-dic: modelos exportados desde el notebook y app simplificada

**Qué pidió el tutor**
1. Que el simulador deje solo el panel principal (formulario, resultado, waterfall y tablas de factores), con los **dos modelos** (Light GBM original y regularizado) y su **comparación**. Se quitaron las pestañas «Prueba con datos reales» y «¿Memoriza o aprende?», y con ellas `validacion.py`, `validar_modelos.py`, `datos_validacion.csv` y `models/validacion.json`.
2. Que el `.joblib` salga **del notebook de Sam**. Ahora la última sección de `notebooks/modelo-regresión.ipynb` (7. Exportación) guarda, sin reentrenar, los modelos ya ajustados en el cuaderno.

**Cómo funciona la exportación**
- Cada modelo se guarda dentro de un `Pipeline` de dos pasos: `codificar` (el `preprocesador` de la sección 3, ajustado con `X_train`) y `modelo`. Así la app le entrega los datos crudos de 24 columnas.
- Antes de guardar, la celda comprueba que el Pipeline con datos crudos da las mismas probabilidades que el cuaderno con datos ya codificados.
- Escribe en `models/`: `light-gbm-original.joblib` y `light-gbm-regularizado.joblib`, un `_meta.json` por cada uno (métricas, columnas, versiones, umbral 0.5) y `modelos_disponibles.json`, el listado que lee `app/prediccion.py`. El predeterminado es Light GBM (original), elegido por validación cruzada.

**Cambios en `app/`**
- `prediccion.py`: carga los modelos desde `models/modelos_disponibles.json` (el predeterminado va primero).
- `app.py`: una sola vista; selector «Light GBM (original) / (regularizado) / Comparar ambos»; en comparación muestra puntaje y dictamen de cada modelo lado a lado, avisa si discrepan y explica cada uno con SHAP.
- `exportar_modelo.py` ya no produce los modelos de la app. Se conserva como verificación independiente y porque `casos.py` y `comparar_modelos_cv.py` usan sus constantes y `cargar_datos`.

**Orden para regenerar**
1. Ejecutar el notebook `modelo-regresión.ipynb` completo (kernel con `notebooks` como directorio de trabajo); la última celda escribe en `models/`.
2. `python app/generar_casos_demo.py`
3. `python app/probar_entrada.py`, `python app/probar_casos.py`, `python app/probar_shap.py`
4. `streamlit run app/app.py`

**Archivos que no se usan y se eliminaron del repo:** los `.joblib` y `_meta.json` antiguos (`modelo_final`, `modelo_regularizado`, `catboost-regularizado`, `random-forest-regularizado`, `regresion-logistica-tradicional`), que se entrenaron con `DEBTINC` (26 columnas) y no encajan con el simulador actual.

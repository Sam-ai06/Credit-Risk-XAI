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
- `app/entrada.py`: función `construir_fila(valores)` que convierte lo que escribe el analista en **una fila de 26 columnas** igual a la matriz de entrenamiento, y `advertencias(valores)` con avisos para el analista.
- `app/app.py`: formulario con las 12 variables originales. Cada dato opcional tiene la casilla «No disponible».
- `app/probar_entrada.py`: prueba automática de que lo anterior es correcto.
- `app/requirements.txt`: dependencias del simulador.

### Por qué se hizo así
1. **El modelo no se entrenó con el CSV crudo.** Se entrenó con `outputs/hmeq_limpio.parquet`, que tiene imputaciones (VALUE con la media, MORTDUE/YOJ/CLAGE/CLNO con 0, DEROG/DELINQ con 0, NINQ con 1), banderas `*_FALTANTE` y columnas derivadas (`YOJ_MONTHS`, `CLAGE_MAYOR_900_MESES`, `CLAGE_CLNO_REVISAR`). Si el simulador entregara solo los datos tecleados, las columnas no coincidirían con las del entrenamiento y la predicción fallaría o saldría mal. `construir_fila` repite esa transformación para un solicitante.
2. **Los valores de reemplazo son los del entrenamiento** (media de VALUE = 102 783,77; medianas 0 y 1), no se recalculan con el solicitante. Están en un único diccionario `REEMPLAZOS`; si el equipo cambia la política de imputación, se actualiza solo ahí.
3. **Las banderas se calculan antes de imputar**, y las columnas derivadas con el dato original, igual que en el notebook 01.
4. **La casilla «No disponible» es necesaria**, no un detalle: en los datos, cuando falta `DEBTINC` ~62 % son morosos (frente a ~9 % cuando existe) y cuando falta `VALUE` ~94 %. Si el formulario obligara a rellenar todo, el simulador nunca mostraría ese efecto.
5. **Avisos al analista** (no bloquean): (a) si faltan 4 o más de las 8 variables clave, porque el entrenamiento descartó esas filas y el modelo no vio casos así; (b) si un valor sale del rango visto en entrenamiento.
6. **`entrada.py` va separado de `app.py`** para poder probarlo sin abrir Streamlit.

### Cómo instalarlo en el repositorio
1. Copiar la carpeta `app/` a la raíz del repositorio (junto a `notebooks/`, `outputs/`, `input/`).
2. En la terminal del Codespace: `pip install streamlit` (si no está instalado).
3. Verificar la lógica: `python app/probar_entrada.py` debe imprimir `OK: construir_fila reproduce las 5677 filas de entrenamiento (26 columnas)`.
4. Abrir el simulador: `streamlit run app/app.py`. Codespaces abre una notificación para el puerto 8501; pulsar «Open in Browser».

### Qué debe verse
- Dos columnas de campos y, abajo, la tabla «Fila que recibirá el modelo» con 26 filas.
- Al marcar «No disponible» en `DEBTINC`, el campo se bloquea, `DEBTINC` aparece como `NaN` y `DEBTINC_FALTANTE` pasa a `1`.
- Al marcar «No disponible» en 4 o más de las 8 variables clave (VALUE, CLAGE, NINQ, CLNO, YOJ, DEROG, DELINQ, DEBTINC) aparece un aviso amarillo.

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

`codificar (one-hot REASON/JOB)` → `imputar (mediana de train; solo DEBTINC tiene nulos)` → `modelo`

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
Aquí solo estaba disponible Random Forest (no hay LightGBM, CatBoost ni SHAP). Con «Random Forest (regularizado)» la comprobación de equivalencia pasó, el AUC de test fue 0,938 (igual que en el análisis previo), y el `.joblib` se cargó en un proceso nuevo y predijo correctamente a partir de filas creadas con `construir_fila`. Las columnas de entrada guardadas coinciden con las 26 de `entrada.py`. Con LightGBM y CatBoost la lógica es la misma, pero **tienes que ejecutarlos tú** en el Codespace.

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
- `app/app.py` actualizado: carga el modelo una sola vez (`st.cache_resource`), muestra en la barra lateral el modelo y sus métricas de test, y debajo del formulario el **puntaje de riesgo**, el **umbral**, el **dictamen** (riesgo alto/bajo) y un mensaje de recomendación. La fila de 26 columnas pasó a un desplegable.
- La verificación de este paso (que el modelo carga, que sus columnas coinciden con `entrada.py` y que predice con solicitudes reales) la hace ahora `app/probar_casos.py` (ver Paso 4). El script `probar_modelo.py`, usado al desarrollar este paso, se eliminó por quedar reemplazado.

### Por qué así
1. **`alinear()` usa `modelo.feature_names_in_`.** Así el simulador siempre entrega al modelo exactamente las columnas con las que se entrenó. Si el equipo quita una columna (por ejemplo `YOJ_MONTHS`), sobra en la fila y se descarta sin error; si añade una (por ejemplo ratios), el error dice qué columna falta y que hay que actualizar `entrada.py`. Evita fallos silenciosos.
2. **Se llama «puntaje de riesgo» y no «probabilidad de impago».** Los modelos se entrenaron con `class_weight='balanced'`, que eleva sus puntajes (en los datos ~20 % fueron morosos, pero un perfil casi vacío da ~68 %). El puntaje sirve para ordenar solicitantes por riesgo, no es una probabilidad calibrada. La pantalla lo explica para no inducir a error.
3. **Errores con mensaje claro:** si falta `models/modelo_final.joblib`, la app dice qué comando ejecutar; si el modelo no carga (por ejemplo, otra versión de scikit-learn), lo muestra en vez de romperse.
4. **El umbral viene del JSON** (`meta["umbral"]`, hoy 0,5). Cuando el equipo lo decida, se cambia en un solo sitio y la app lo refleja.
5. **El resultado se actualiza en vivo** al cambiar cualquier campo; no hay botón, para que el analista vea el efecto de cada dato (por ejemplo, marcar `DEBTINC` como no disponible).

### Cómo instalarlo y probarlo (desde la raíz del repo)
1. Tener `prediccion.py` y `app.py` en `app/`, y el modelo exportado en `models/` (Paso 2a).
2. `python app/probar_casos.py` (ver Paso 4) debe terminar con `OK: pruebas del Paso 4 terminadas.`
3. `streamlit run app/app.py`. Debe verse la barra lateral con el modelo y sus métricas, y el bloque «Resultado del modelo» bajo el formulario.

### Qué debe verse al probar el simulador
- Con los valores por defecto (un perfil típico) el puntaje debe ser bajo.
- Subir `DELINQ` a 5 o más debe subir el puntaje de forma clara.
- Marcar «No disponible» en `DEBTINC` o en `VALUE` debe subirlo mucho.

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
4. **Etiquetas legibles:** `DEBTINC_FALTANTE` se muestra como «DEBTINC no disponible». Es el factor que más pesa en muchos casos, y así el analista lo entiende sin conocer los nombres internos.
5. **`shap` se importa solo al usarlo.** Si no está instalado, el resto del simulador funciona y se muestra un aviso con el comando de instalación.
6. **Manejo de formas:** según el modelo y la versión de SHAP, el resultado puede venir con una capa por clase; el código toma siempre la clase «moroso» (BAD = 1).

### Cómo probarlo (desde la raíz del repo)
1. Copiar `explicacion.py` y `probar_shap.py` a `app/`, y reemplazar `app.py` y `DOCUMENTACION.md`.
2. `python app/probar_shap.py`. Debe imprimir, para cada solicitud, el puntaje, el reconstruido por SHAP (iguales, diferencia ~1e-8 o menor), los factores que suben y bajan, y terminar con `OK: la explicación SHAP es coherente con el modelo.` También crea `app/ejemplo_waterfall.png`.
3. `streamlit run app/app.py` y comprobar que debajo del dictamen aparece el gráfico y las dos tablas, y que cambian al modificar los campos.

### Qué debe verse
- Marcar «No disponible» en `DEBTINC`: la barra «DEBTINC no disponible» aparece en rojo, arriba del todo.
- Subir `DELINQ`: la barra de `DELINQ` crece en rojo.
- Un perfil de bajo riesgo (valores por defecto): predominan barras azules.

### Qué no se pudo comprobar fuera del Codespace
En el entorno donde se escribió el código no estaban instaladas `shap` ni LightGBM, así que el cálculo SHAP real y el dibujo del waterfall **solo se verifican ejecutando `probar_shap.py` en el Codespace**. Se probaron aquí el manejo de formas (2D y 3D), la tabla de factores y las etiquetas. Si aparece un error con la versión de `shap`, copiar el mensaje completo y el resultado de `pip show shap lightgbm`.

---

## Paso 4 · Pruebas con solicitudes reales y casos de demostración

### Qué se hizo
- `app/casos.py`: recorre las **1.136 solicitudes del conjunto de prueba** por el mismo camino del analista (datos crudos del CSV → `construir_fila` → modelo) y por el del notebook (matriz limpia → modelo).
- `app/probar_casos.py`: tres pruebas automáticas (ver abajo).
- `app/generar_casos_demo.py`: crea `app/casos_demo.csv` con 6 solicitudes reales **del conjunto de prueba**: un aprobado correcto, un rechazado correcto, un rechazado sin `DEBTINC`, un falso positivo, un falso negativo y un caso límite cerca del umbral.
- `app/app.py`: nueva sección «Casos reales» en la barra lateral. Se elige un caso, se pulsa «Cargar en el formulario» y se rellenan todos los campos (incluidas las casillas «No disponible»). Si `casos_demo.csv` no existe, la sección simplemente no aparece.
- `app/entrada.py`: ahora `LOAN` vacío da un error claro («LOAN (monto del préstamo) es obligatorio») en lugar de un error técnico.
- `app/generar_requirements.py`: escribe `app/requirements.txt` con las versiones exactas instaladas (necesario para el despliegue).

### Por qué así
1. **Probar el camino completo, no solo el modelo.** Que el modelo funcione en el notebook no garantiza que el simulador le pase bien los datos. La prueba 1 exige que ambos caminos den el mismo puntaje en **todas** las filas de prueba (diferencia < 1e-9) y que el AUC por el camino del simulador coincida con el del JSON. Si algo en `entrada.py` se desvía, esta prueba lo detecta.
2. **Casos solo del conjunto de prueba.** Las solicitudes que el modelo usó para entrenar saldrían con puntajes mejores de lo real y darían una demostración engañosa.
3. **Se incluyen los errores del modelo.** Un falso positivo y un falso negativo son honestos y útiles: muestran que SHAP permite entender *por qué* el modelo se equivocó, y los tutores suelen preguntar por ellos.
4. **Casos extremos que no deben romper la app:** solo el monto, valores absurdos, todo en cero, una ocupación nunca vista (el codificador la ignora) y `LOAN` vacío.
5. **Comprobaciones de sentido** con un perfil típico: más mora (`DELINQ`, `DEROG`), `DEBTINC` o `VALUE` no disponibles, o `DEBTINC` muy alto deben subir el puntaje. No son una garantía matemática (LightGBM no impone monotonía), pero si alguna falla hay que revisarlo antes de la sustentación.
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
- Caso 3 (rechazado sin `DEBTINC`): la casilla «No disponible» de `DEBTINC` marcada y la barra «DEBTINC no disponible» en rojo.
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

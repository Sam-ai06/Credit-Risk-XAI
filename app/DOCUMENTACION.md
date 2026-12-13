# Simulador Streamlit · documentación paso a paso

Responsable: simulador (Streamlit). La app y sus pruebas viven en `app/`; el notebook de modelos se usa para entrenar y exportar los modelos que consume.

## Mapa de pasos

| Paso | Qué se hace | Estado |
|---|---|---|
| 1 | Formulario + construcción de la fila de entrada (misma transformación que el entrenamiento) | **Hecho** |
| 2a | Exportar cuatro modelos entrenados en el notebook, cada uno como Pipeline con metadatos | **Implementado** (ejecutar la última celda del notebook para generar los artefactos) |
| 2b | Seleccionar y cargar un modelo en el simulador; mostrar puntaje + dictamen | **Implementado** |
| 3 | Explicación SHAP del solicitante (gráfico waterfall) | **Implementado** (explicador para árboles y regresión logística) |
| 4 | Pruebas con casos reales del dataset y manejo de errores | **Verificado localmente** |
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

### Configuración del modelo
| Parámetro | Fuente | Estado / nota |
|---|---|---|
| Umbral de decisión (aprobar / rechazar) | equipo | Actualmente 0,5; validar según el costo de falsos positivos y falsos negativos. |
| Columnas finales del modelo | `notebooks/modelo-regresión.ipynb` y `app/entrada.py` | Deben coincidir; actualizar `construir_fila` si se cambian. |

---

## Paso 2a · Exportar modelos entrenados en el notebook

### Qué se exporta
La última celda de `notebooks/modelo-regresión.ipynb` pasa al exportador los objetos que el notebook ya ajustó. Se exportan cuatro opciones: regresión logística tradicional y Random Forest, LightGBM y CatBoost regularizados. No se incluyen Lasso, las variantes de árboles originales ni los experimentos sin `DEBTINC`.

Cada opción se guarda como Pipeline completo en `models/`: codificación one-hot e imputación de `DEBTINC` en todos; la regresión logística incluye además el escalador que ajustó el notebook. Los modelos de árboles no se escalan. El exportador no instancia ni vuelve a entrenar los estimadores.

El manifiesto `models/modelos_disponibles.json` enumera las opciones y su modelo predeterminado. Cada `.joblib` tiene un JSON de metadatos asociado con columnas, semilla, split, métricas train/test, umbral y versiones de librerías.

Antes de guardar, el exportador contrasta las probabilidades de cada Pipeline con las de los estimadores ajustados por el notebook en el mismo conjunto de test (tolerancia `1e-9`) y detiene la exportación si no coinciden.

### Cómo generar los artefactos
1. Ejecuta `notebooks/modelo-regresión.ipynb` de principio a fin. El notebook usa semilla 865 y split estratificado 80/20.
2. Ejecuta la última celda, que guarda los cuatro `.joblib`, sus JSON y `models/modelos_disponibles.json` en `models/`.
3. La app carga las opciones del manifiesto; no ejecutes `python app/exportar_modelo.py` para entrenar o exportar. Ese módulo solo recibe los modelos ya ajustados por el notebook.

---

## Paso 2b · Cargar el modelo y mostrar el dictamen

### Qué se hizo
- `app/prediccion.py`: `listar_modelos()` lee el manifiesto y `cargar(nombre)` carga el Pipeline y sus metadatos; `evaluar()` devuelve puntaje y dictamen.
- `app/app.py`: la barra lateral permite seleccionar un modelo, muestra sus métricas y conserva el **puntaje**, el **umbral** y el **dictamen**.
- `app/probar_modelo.py`: verifica las cuatro opciones con solicitudes de ejemplo.

### Por qué así
1. **`alinear()` usa `modelo.feature_names_in_`.** Así el simulador siempre entrega al modelo exactamente las columnas con las que se entrenó. Si el equipo quita una columna (por ejemplo `YOJ_MONTHS`), sobra en la fila y se descarta sin error; si añade una (por ejemplo ratios), el error dice qué columna falta y que hay que actualizar `entrada.py`. Evita fallos silenciosos.
2. **Se llama «puntaje de riesgo» y no «probabilidad calibrada de impago».** La regresión logística tradicional no usa pesos de clase; los árboles regularizados sí ajustan la clase minoritaria. Ninguno se calibró posteriormente, así que el puntaje sirve como apoyo para ordenar solicitudes, no como una probabilidad garantizada.
3. **Errores con mensaje claro:** si falta el manifiesto o un artefacto, la app informa que se debe ejecutar la última celda del notebook; si un modelo no carga, muestra el error en vez de fallar silenciosamente.
4. **El umbral viene del JSON** (`meta["umbral"]`, hoy 0,5). Cuando el equipo lo decida, se cambia en un solo sitio y la app lo refleja.
5. **El resultado se actualiza en vivo** al cambiar cualquier campo; no hay botón, para que el analista vea el efecto de cada dato (por ejemplo, marcar `DEBTINC` como no disponible).

### Cómo instalarlo y probarlo (desde la raíz del repo)
1. Asegúrate de haber generado los artefactos del paso 2a.
2. `python app/probar_modelo.py` debe cargar cada opción, comprobar las columnas contra `entrada.py` y predecir para solicitudes reales.
3. `streamlit run app/app.py`. Debe verse la barra lateral con el modelo y sus métricas, y el bloque «Resultado del modelo» bajo el formulario.

### Qué debe verse al probar el simulador
- Con los valores por defecto (un perfil típico) el puntaje debe ser bajo.
- Subir `DELINQ` a 5 o más debe subir el puntaje de forma clara.
- Marcar «No disponible» en `DEBTINC` o en `VALUE` debe subirlo mucho.

### Limitación al interpretar `probar_modelo.py`
Las filas de ejemplo salen de todo el CSV, así que algunas estuvieron en el entrenamiento y sus puntajes se ven mejores de lo que sería con solicitudes nuevas. Para evaluar el modelo se usan las métricas del conjunto de test (barra lateral).

---

## Paso 3 · Explicación SHAP de cada decisión

### Qué se hizo
- `app/explicacion.py` (sin Streamlit): `crear_explicador()`, `explicar()`, `figura_waterfall()` y `tabla_factores()`.
- `app/app.py` actualizado: bajo el dictamen aparece «¿Por qué este puntaje?», con el gráfico waterfall del solicitante y dos tablas: los 5 factores que más **suben** el riesgo y los 5 que más lo **bajan**.
- `app/probar_shap.py`: prueba automática; guarda un waterfall de ejemplo en `app/ejemplo_waterfall.png` (útil para las diapositivas).

### Por qué así
1. **Explicador según el estimador.** Los árboles usan `TreeExplainer`; la regresión logística usa `LinearExplainer` con referencia en cero, el promedio de las variables tras el escalado. Ambos reciben las variables después de todo el preprocesamiento del Pipeline, no la fila cruda.
2. **Comprobación interna:** en regresión logística y boosting, la app aplica la función logística a `base + suma de barras`; en Random Forest compara directamente esa suma con la salida del modelo. Si no coinciden (más de 1e-4) muestra un aviso. `probar_shap.py` comprueba cada opción con tres solicitudes reales.
3. **Escala explícita:** logística y boosting se explican en log-odds; Random Forest, en la escala de salida del modelo. Las tablas identifican la escala para no presentar como equivalentes contribuciones de distinto tipo.
4. **Etiquetas legibles:** `DEBTINC_FALTANTE` se muestra como «DEBTINC no disponible». Es el factor que más pesa en muchos casos, y así el analista lo entiende sin conocer los nombres internos.
5. **`shap` se importa solo al usarlo.** Si no está instalado, el resto del simulador funciona y se muestra un aviso con el comando de instalación.
6. **Manejo de formas:** según el modelo y la versión de SHAP, el resultado puede venir con una capa por clase; el código toma siempre la clase «moroso» (BAD = 1).

### Cómo probarlo (desde la raíz del repo)
1. Asegúrate de haber generado los artefactos del paso 2a.
2. `python app/probar_shap.py`. Comprueba los cuatro modelos y debe terminar con `OK: la explicación SHAP es coherente con el modelo.` También crea `app/ejemplo_waterfall.png`.
3. `streamlit run app/app.py` y comprobar que debajo del dictamen aparece el gráfico y las dos tablas, y que cambian al modificar los campos.

### Qué debe verse
- Marcar «No disponible» en `DEBTINC`: la barra «DEBTINC no disponible» aparece en rojo, arriba del todo.
- Subir `DELINQ`: la barra de `DELINQ` crece en rojo.
- Un perfil de bajo riesgo (valores por defecto): predominan barras azules.

### Valores mostrados
Para la regresión logística, los valores del gráfico y la tabla están estandarizados, porque así los recibe ese estimador. Para los árboles se muestran los valores codificados e imputados que reciben sus estimadores.

---

## Paso 4 · Pruebas con solicitudes reales y casos de demostración

### Qué se hizo
- `app/casos.py`: recorre las **1.136 solicitudes del conjunto de prueba** por el mismo camino del analista (datos crudos del CSV → `construir_fila` → modelo) y por el del notebook. `probar_casos.py` comprueba los cuatro artefactos.
- `app/probar_casos.py`: tres pruebas automáticas (ver abajo).
- `app/generar_casos_demo.py`: crea `app/casos_demo.csv` con 6 solicitudes reales **del conjunto de prueba**: un aprobado correcto, un rechazado correcto, un rechazado sin `DEBTINC`, un falso positivo, un falso negativo y un caso límite cerca del umbral.
- `app/app.py`: nueva sección «Casos reales» en la barra lateral. Se elige un caso, se pulsa «Cargar en el formulario» y se rellenan todos los campos (incluidas las casillas «No disponible»). Si `casos_demo.csv` no existe, la sección simplemente no aparece.
- `app/entrada.py`: ahora `LOAN` vacío da un error claro («LOAN (monto del préstamo) es obligatorio») en lugar de un error técnico.
- `app/generar_requirements.py`: escribe `app/requirements.txt` con las versiones exactas instaladas (necesario para el despliegue).

### Por qué así
1. **Probar el camino completo, no solo el modelo.** Que el modelo funcione en el notebook no garantiza que el simulador le pase bien los datos. La prueba exige para cada modelo que ambos caminos den el mismo puntaje en **todas** las filas de prueba (diferencia < 1e-9) y que el AUC por el camino del simulador coincida con el JSON.
2. **Casos solo del conjunto de prueba.** Las solicitudes que el modelo usó para entrenar saldrían con puntajes mejores de lo real y darían una demostración engañosa.
3. **Se incluyen los errores del modelo.** Un falso positivo y un falso negativo son honestos y útiles: muestran que SHAP permite entender *por qué* el modelo se equivocó, y los tutores suelen preguntar por ellos.
4. **Casos extremos que no deben romper la app:** solo el monto, valores absurdos, todo en cero, una ocupación nunca vista (el codificador la ignora) y `LOAN` vacío.
5. **Comprobaciones de sentido** con un perfil típico: más mora (`DELINQ`, `DEROG`), `DEBTINC` o `VALUE` no disponibles, o `DEBTINC` muy alto deben subir el puntaje. No son una garantía matemática (LightGBM no impone monotonía), pero si alguna falla hay que revisarlo antes de la sustentación.
6. **Los valores iniciales de los campos viven en `st.session_state`** (en lugar de `value=`), porque así el botón «Cargar» puede cambiarlos sin que Streamlit muestre avisos.

### Cómo ejecutarlo (desde la raíz del repo)
1. `python app/probar_entrada.py` → debe seguir diciendo `OK: construir_fila reproduce las 5677 filas…`.
2. `python app/probar_casos.py` → debe mostrar 1.136 filas y equivalencia con el notebook para cada modelo. La sección de comprobaciones de sentido evalúa el modelo predeterminado.
3. `python app/generar_casos_demo.py` → imprime los 6 casos y crea `app/casos_demo.csv`.
4. `python app/generar_requirements.py` → fija las versiones.
5. `streamlit run app/app.py` → en la barra lateral aparece «Casos reales».

### Qué debe verse
- Caso 1 (aprobado): puntaje bajo y barras azules en el waterfall.
- Caso 3 (rechazado sin `DEBTINC`): la casilla «No disponible» de `DEBTINC` marcada y la barra «DEBTINC no disponible» en rojo.
- Casos 4 y 5: el dictamen contradice la realidad indicada en el cuadro azul de la barra lateral.

### Cómo generar y verificar
Ejecuta primero el notebook hasta la última celda de exportación. Luego `python app/probar_casos.py` valida los cuatro modelos y `python app/generar_casos_demo.py` genera los casos para la app.

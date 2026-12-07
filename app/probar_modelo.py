"""Prueba del Paso 2b. Ejecutar desde la RAIZ del repo:  python app/probar_modelo.py
Carga el modelo exportado, verifica que sus columnas coinciden con entrada.py y predice
con solicitudes reales del CSV (resultado y BAD real lado a lado)."""
import sys
import pandas as pd
sys.path.insert(0, 'app')
import entrada as E
import prediccion as P

modelo, meta = P.cargar()
print('Modelo:', meta['modelo'], '| AUC test', round(meta['metricas_test']['auc'], 3))
print('Columnas del modelo == columnas de entrada.py:', list(modelo.feature_names_in_) == E.COLUMNAS_MODELO)
for a in P.avisos_version(meta):
    print('AVISO:', a)

datos = pd.read_csv('input/hmeq.csv')
print('\nfila | BAD real | puntaje | dictamen')
for i in [0, 4, 5, 100, 2000, 3000, 5000]:
    r = datos.loc[i]
    vals = {k: (None if pd.isna(r[k]) else r[k]) for k in ['LOAN'] + E.NUMERICAS_OPCIONALES + E.CATEGORICAS}
    res = P.evaluar(modelo, E.construir_fila(vals), meta['umbral'])
    print(f"{i:5d} | {int(r.BAD):8d} | {res['puntaje']:.3f}   | {'ALTO' if res['riesgo_alto'] else 'bajo'}")
# columna de más: se descarta; columna de menos: error claro
f = E.construir_fila({'LOAN': 15000}); f['EXTRA'] = 1
P.evaluar(modelo, f, 0.5); print('\nColumna sobrante: descartada sin error (OK)')
try:
    P.evaluar(modelo, E.construir_fila({'LOAN': 15000}).drop(columns=['DELINQ']), 0.5)
except ValueError as e:
    print('Columna faltante: error claro (OK) ->', str(e)[:70], '...')

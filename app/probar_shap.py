"""Prueba del Paso 3. Ejecutar desde la RAIZ del repo:  python app/probar_shap.py
Para 3 solicitudes reales calcula la explicación SHAP, comprueba que la suma de las barras reproduce
EXACTAMENTE el puntaje del modelo y guarda un waterfall de ejemplo en app/ejemplo_waterfall.png."""
import sys
import matplotlib
matplotlib.use('Agg')
import pandas as pd
sys.path.insert(0, 'app')
import entrada as E
import prediccion as P
import explicacion as X

datos = pd.read_csv('input/hmeq.csv')
for nombre in P.listar_modelos():
    modelo, meta = P.cargar(nombre)
    explicador = X.crear_explicador(modelo)
    print(f"\n=== {nombre} ===")
    for i in [3000, 4, 100]:
        r = datos.loc[i]
        vals = {k: (None if pd.isna(r[k]) else r[k]) for k in
                ['LOAN'] + E.NUMERICAS_OPCIONALES + E.CATEGORICAS}
        fila = E.construir_fila(vals)
        res = P.evaluar(modelo, fila, meta['umbral'])
        ex = X.explicar(modelo, explicador, fila)
        dif = abs(ex['puntaje_reconstruido'] - res['puntaje'])
        print(f"fila {i} | BAD real {int(r.BAD)} | puntaje {res['puntaje']:.3f} | "
              f"reconstruido por SHAP {ex['puntaje_reconstruido']:.3f} | "
              f"escala {ex['escala']} | diferencia {dif:.2e}")
        assert dif < 1e-4, f'SHAP no reproduce el puntaje de {nombre}'
        suben, bajan = X.tabla_factores(ex, k=3)
        columna_impacto = f"Impacto ({ex['escala']})"
        print('  suben :', ', '.join(f"{a} ({b:+.2f})" for a, b in
                                     zip(suben['Factor'], suben[columna_impacto])))
        print('  bajan :', ', '.join(f"{a} ({b:+.2f})" for a, b in
                                     zip(bajan['Factor'], bajan[columna_impacto])))
        if i == 100:
            X.figura_waterfall(ex).savefig('app/ejemplo_waterfall.png', dpi=110, bbox_inches='tight')
            print('  waterfall guardado en app/ejemplo_waterfall.png')
print('\nOK: la explicación SHAP es coherente con el modelo.')

"""Prueba del Paso 4. Ejecutar desde la RAIZ del repo:  python app/probar_casos.py
1) El simulador (datos crudos -> construir_fila -> modelo) da LO MISMO que el notebook en TODAS las filas de prueba.
2) Casos extremos: no deben romper la app.  3) Comprobaciones de sentido (más mora -> más riesgo)."""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, 'app')
import casos as C
import entrada as E
import prediccion as P

print('=== 1. Simulador vs. notebook en el conjunto de prueba ===')
for nombre in P.listar_modelos():
    modelo, meta = P.cargar(nombre)
    t = C.evaluar_test(modelo)
    dif = np.abs(t['puntaje'] - t['puntaje_matriz']).max()
    print(f"{nombre}: filas {len(t)} | diferencia máxima entre ambos caminos: {dif:.2e}")
    assert dif < 1e-9, f'El simulador NO reproduce al notebook para {nombre}'
    auc = roc_auc_score(t['BAD'], t['puntaje'])
    print(f"  AUC del simulador: {auc:.3f} (metadatos: {meta['metricas_test']['auc']:.3f})")
    assert abs(auc - meta['metricas_test']['auc']) < 1e-9
    alto = t['puntaje'] >= meta['umbral']
    print(f"  Umbral {meta['umbral']}: recall {alto[t.BAD == 1].mean():.3f} | "
          f"precisión {t.BAD[alto].mean():.3f} | rechaza {alto.mean():.1%}")

modelo, meta = P.cargar()

print('\n=== 2. Casos extremos (no deben romper la app) ===')
def puntaje(v):
    return P.evaluar(modelo, E.construir_fila(v), meta['umbral'])['puntaje']
casos_ext = {
    'Solo el monto (todo lo demás sin dato)': {'LOAN': 15000},
    'Valores extremos': {'LOAN': 1e6, 'MORTDUE': 5e6, 'VALUE': 1, 'YOJ': 80, 'DEROG': 50, 'DELINQ': 50,
                         'CLAGE': 5000, 'NINQ': 100, 'CLNO': 500, 'DEBTINC': 500, 'REASON': 'DebtCon', 'JOB': 'Mgr'},
    'Todo en cero': {'LOAN': 0, 'MORTDUE': 0, 'VALUE': 0, 'YOJ': 0, 'DEROG': 0, 'DELINQ': 0, 'CLAGE': 0,
                     'NINQ': 0, 'CLNO': 0, 'DEBTINC': 0, 'REASON': 'HomeImp', 'JOB': 'Other'},
    'Ocupación nunca vista': {'LOAN': 15000, 'JOB': 'Astronauta', 'REASON': 'DebtCon'},
}
for nombre, v in casos_ext.items():
    print(f"  {nombre:42s} puntaje {puntaje(v):.3f} | avisos: {len(E.advertencias(v))}")
try:
    E.construir_fila({'LOAN': None}); print('  LOAN vacío: NO dio error (REVISAR)')
except ValueError as e:
    print('  LOAN vacío: error claro (OK) ->', e)

print('\n=== 3. Comprobaciones de sentido (perfil típico) ===')
base = {'LOAN': 16300, 'MORTDUE': 65019, 'VALUE': 89235, 'REASON': 'DebtCon', 'JOB': 'Other', 'YOJ': 7,
        'DEROG': 0, 'DELINQ': 0, 'CLAGE': 173, 'NINQ': 1, 'CLNO': 20, 'DEBTINC': 35}
p0 = puntaje(base)
print(f"  Perfil típico: {p0:.3f}")
for nombre, cambio in [('DELINQ = 5', {'DELINQ': 5}), ('DEROG = 3', {'DEROG': 3}),
                       ('DEBTINC no disponible', {'DEBTINC': None}), ('VALUE no disponible', {'VALUE': None}),
                       ('DEBTINC = 60', {'DEBTINC': 60})]:
    p1 = puntaje({**base, **cambio})
    print(f"  {nombre:24s} -> {p1:.3f}  {'OK, sube' if p1 > p0 else 'REVISAR: no sube'}")
print('\nOK: pruebas del Paso 4 terminadas.')

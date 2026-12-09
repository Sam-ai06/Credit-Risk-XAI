"""Prueba del Paso 1. Ejecutar desde la RAIZ del repo:  python app/probar_entrada.py
Comprueba que construir_fila() reproduce EXACTAMENTE la matriz de entrenamiento (5677 filas)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'app')
import entrada as E
orig = pd.read_csv('input/hmeq.csv')
c8 = ['VALUE','CLAGE','NINQ','CLNO','YOJ','DEROG','DELINQ','DEBTINC']   # filtro de filas del notebook 01 (incluye DEBTINC)
inter = orig.loc[~orig[c8].isna().all(axis=1)]; base = inter.loc[~inter[c8].isna().sum(axis=1).ge(4)].copy()
# matriz de entrenamiento, replicando el notebook 01 (como en repro.py)
d = base.copy()
for v in orig.columns[orig.isna().any()]: d[f'{v}_FALTANTE'] = base[v].isna().astype('int8')
for v in ['REASON','JOB']: d[v] = d[v].fillna('Not specified')
rep = {'MORTDUE':0,'VALUE':base.VALUE.mean(),'YOJ':0,'DEROG':base.DEROG.median(),'DELINQ':base.DELINQ.median(),'NINQ':base.NINQ.median(),'CLAGE':0,'CLNO':0}
d = d.fillna(rep); d['YOJ_MONTHS']=d.YOJ*12
d['CLAGE_MAYOR_900_MESES']=base.CLAGE.gt(900).astype('int8'); d['CLAGE_CLNO_REVISAR']=(base.CLNO.eq(0)&base.CLAGE.gt(0)).astype('int8')
esperado = d.drop(columns=['BAD'])[E.COLUMNAS_MODELO].reset_index(drop=True)
filas = []
for _, r in base.iterrows():
    vals = {k: (None if pd.isna(r[k]) else r[k]) for k in ['LOAN']+E.NUMERICAS_OPCIONALES+E.CATEGORICAS}
    filas.append(E.construir_fila(vals))
obtenido = pd.concat(filas, ignore_index=True)
pd.testing.assert_frame_equal(obtenido, esperado, check_dtype=False, check_categorical=False, check_exact=False, rtol=1e-12)
print('OK: construir_fila reproduce las', len(base), f'filas de entrenamiento ({len(E.COLUMNAS_MODELO)} columnas)')

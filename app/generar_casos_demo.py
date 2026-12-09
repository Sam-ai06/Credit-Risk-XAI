"""Genera app/casos_demo.csv: solicitudes REALES del conjunto de prueba para cargar en el simulador.
Ejecutar desde la RAIZ del repo:  python app/generar_casos_demo.py
Incluye aciertos y también errores del modelo (falso positivo y falso negativo): es más honesto mostrarlos."""
import sys
sys.path.insert(0, 'app')
import casos as C
import prediccion as P

modelo, meta = P.cargar()
umbral = meta['umbral']
t = C.evaluar_test(modelo)


def elegir(mascara, cuantil, usados):
    c = t[mascara & ~t.ID_FILA.isin(usados)].sort_values('puntaje')
    return None if c.empty else c.iloc[int(round(cuantil * (len(c) - 1)))]


historial = (t.DELINQ.fillna(0) + t.DEROG.fillna(0)) > 0          # tiene mora o reportes negativos
faltantes = t[['MORTDUE', 'VALUE', 'YOJ', 'DEROG', 'DELINQ', 'CLAGE', 'NINQ', 'CLNO']].isna().sum(axis=1)
reglas = [
    ('Aprobado (acierto)',                  (t.BAD == 0) & (t.puntaje < umbral) & ~historial, 0.2),
    ('Rechazado por historial (acierto)',   (t.BAD == 1) & (t.puntaje >= umbral) & historial, 0.8),
    ('Rechazado con datos faltantes (acierto)', (t.BAD == 1) & (t.puntaje >= umbral) & (faltantes >= 2), 0.5),
    ('Falso positivo (el modelo se equivoca)', (t.BAD == 0) & (t.puntaje >= umbral), 0.5),
    ('Falso negativo (el modelo se equivoca)', (t.BAD == 1) & (t.puntaje < umbral), 0.5),
]
usados, filas = [], []
for titulo, mascara, q in reglas:
    r = elegir(mascara, q, usados)
    if r is not None:
        usados.append(r.ID_FILA); filas.append((titulo, r))
r = t.loc[(t.puntaje - umbral).abs().sort_values().index[0]]
if r.ID_FILA not in usados:
    filas.append(('Caso límite (cerca del umbral)', r))

salida = []
for n, (titulo, r) in enumerate(filas, 1):
    d = r[['ID_FILA', 'BAD', 'puntaje'] + C.VARIABLES].to_dict()
    d['etiqueta'] = f"{n}. {titulo} · fila {int(r.ID_FILA)}"
    salida.append(d)
import pandas as pd
df = pd.DataFrame(salida)[['etiqueta', 'ID_FILA', 'BAD', 'puntaje'] + C.VARIABLES]
df.to_csv('app/casos_demo.csv', index=False)
print(df[['etiqueta', 'BAD', 'puntaje', 'VALUE', 'DELINQ', 'DEROG']].round(3).to_string(index=False))
print('\nGuardado: app/casos_demo.csv')

"""Escribe app/requirements.txt con las versiones EXACTAS instaladas en este entorno.
Ejecutar desde la RAIZ del repo (con el .venv activo):  python app/generar_requirements.py"""
from importlib.metadata import version
paquetes = ['streamlit', 'pandas', 'numpy', 'joblib', 'matplotlib', 'scikit-learn', 'shap', 'lightgbm', 'catboost']
with open('app/requirements.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(f'{p}=={version(p)}' for p in paquetes) + '\n')
print(open('app/requirements.txt', encoding='utf-8').read())

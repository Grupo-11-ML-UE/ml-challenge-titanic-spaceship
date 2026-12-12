# ML Challenge · Grupo 11

Actividad 1 de *Machine Learning: aprendizaje supervisado, no supervisado y reforzado*
(Máster Universitario en Inteligencia Artificial, Universidad Europea, 2026-27).

**Equipo:** Daniel Díaz Nogales, Jose Javier Escudero Gómez, Catalina Ntongono Ondo Bindang,
Alejandro Tapia Martínez.

**Challenge:** [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic). Es una clasificación binaria: predecir si cada pasajero fue transportado a otra dimensión.

## Estructura

```text
data/          # CSV de Kaggle (no se suben; ver data/README.md)
notebooks/     # 01_eda … 05_evaluation, uno por responsable
src/           # código común: datos (data.py), preprocesado (preprocessing.py) y evaluación (evaluation.py)
results/       # métricas, figuras y envío a Kaggle
```

## Cómo ejecutarlo

```bash
git clone git@github.com:Grupo-11-ML-UE/ml-challenge.git
cd ml-challenge
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Después descarga los datos (`data/README.md`) y ejecuta los notebooks en orden, del 01 al 05.

## Reglas comunes

- Semilla `RANDOM_STATE = 42` en todo lo aleatorio.
- Datos con `src.data.load_data()` y validación con `src.data.get_cv()` (5 folds estratificados).
- Cada modelo va en `Pipeline([("prep", build_preprocessor()), ("model", ...)])`, sin data leakage.
- Métrica principal: accuracy (la de Kaggle), más F1, ROC-AUC y matriz de confusión.
- Código en inglés y comentarios en español.

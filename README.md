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


# ML Challenge · Grupo 11 · Spaceship Titanic

Actividad 1 de *Machine Learning: aprendizaje supervisado, no supervisado y reforzado*
(Máster Universitario en Inteligencia Artificial, Universidad Europea, 2026-27).

Resolvemos la competición de Kaggle
[Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) de principio a fin:
comprensión del problema, EDA, preprocesado, modelos, optimización, evaluación y conclusiones.

## El problema

Cada fila es un pasajero de una nave espacial que chocó con una anomalía. Hay que predecir
`Transported`: si el pasajero fue transportado a otra dimensión (sí o no).

- **Tipo de problema:** clasificación binaria supervisada.
- **Datos:** `train.csv` (8.693 pasajeros, con la respuesta) y `test.csv` (sin la respuesta).
- **Métrica principal:** accuracy (la de Kaggle), apoyada en F1, ROC-AUC y matriz de confusión.
  Las dos clases están equilibradas (50,4 % / 49,6 %).
- **Enfoque:** comparar varios modelos vistos en clase y combinar uno no supervisado
  (K-means sobre los gastos) con los clasificadores.

## Estructura del repositorio

```
ml-challenge/
├── data/                 # los CSV de Kaggle NO se suben (ver data/README.md)
├── notebooks/
│   ├── 01_eda.ipynb              # comprensión del problema y análisis exploratorio
│   ├── 02_preprocessing.ipynb    # preprocesado
│   ├── 03_models_linear.ipynb    # regresión logística, KNN y SVM
│   ├── 04_models_trees.ipynb     # árbol, Random Forest y Gradient Boosting
│   └── 05_evaluation.ipynb       # comparativa final y envío a Kaggle
├── src/
│   ├── data.py                   # load_data() y get_cv(): carga común y validación
│   ├── preprocessing.py          # build_preprocessor(): preprocesado compartido
│   └── evaluation.py             # evaluación común
├── results/
│   ├── figures/                  # gráficos
│   ├── metrics_<modelo>.csv      # métricas de cada modelo
│   └── submission.csv            # predicciones para Kaggle
├── README.md
└── requirements.txt
```

## Cómo ejecutarlo

### 1. Clonar el repositorio

```bash
git clone git@github.com:Grupo-11-ML-UE/ml-challenge.git
# o por HTTPS, si no tienes clave SSH:
# git clone https://github.com/Grupo-11-ML-UE/ml-challenge.git
cd ml-challenge
```

### 2. Crear el entorno e instalar las dependencias

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\activate
# Mac / Linux:           source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Descargar los datos

Los CSV de Kaggle no se incluyen en el repositorio porque las normas de la competición no
permiten redistribuirlos. Hay que descargarlos y dejarlos en `data/`:

- Desde la pestaña **Data** de la competición (requiere cuenta gratuita de Kaggle), o
- con la CLI de Kaggle:
  ```bash
  kaggle competitions download -c spaceship-titanic
  ```

Tras descomprimir, deben existir `data/train.csv` y `data/test.csv`.

### 4. Ejecutar los notebooks

Ejecutarlos **en orden, del 01 al 05**, con *Run All*:

```bash
jupyter lab
```

| # | Notebook | Contenido |
|---|----------|-----------|
| 01 | `01_eda.ipynb` | Comprensión del problema, estadísticos, distribuciones, outliers, correlaciones e hipótesis |
| 02 | `02_preprocessing.ipynb` | Nulos, variables derivadas, `log1p`, escalado, one-hot y cluster de gasto |
| 03 | `03_models_linear.ipynb` | Regresión logística, KNN y SVM con `GridSearchCV` |
| 04 | `04_models_trees.ipynb` | Árbol de decisión, Random Forest y Gradient Boosting con `GridSearchCV` |
| 05 | `05_evaluation.ipynb` | Comparativa, matriz de confusión, curva ROC, análisis de errores y envío a Kaggle |

## Reglas comunes del proyecto

Para que los resultados sean reproducibles y comparables entre modelos:

- **Semilla:** `RANDOM_STATE = 42` en todo lo aleatorio.
- **Carga de datos:** `src/data.py`, función `load_data()`, que devuelve `X` e `y` a partir de `train.csv`.
  `test.csv` solo se usa en el envío final a Kaggle.
- **Validación:** `src.data.get_cv()`, que equivale a
  `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Preprocesado:** `src/preprocessing.py`, función `build_preprocessor()`. Cada modelo va en un
  `Pipeline` para que imputación y escalado se ajusten solo con el trozo de entrenamiento de cada
  fold y no haya *data leakage*.
- **Resultados:** cada modelo guarda `results/metrics_<modelo>.csv` con las columnas `model`,
  `params`, `cv_accuracy_mean`, `cv_accuracy_std`, `f1` y `roc_auc`.
- **Estilo:** código y nombres en inglés, comentarios en español.

## Hallazgos principales del EDA

- Las clases están equilibradas, por lo que accuracy es una métrica fiable.
- Todas las columnas (salvo `PassengerId` y `Transported`) tienen entre un 2 % y un 2,5 % de nulos;
  el 24 % de las filas tiene al menos uno.
- `CryoSleep` es la variable más informativa: 81,8 % de transportados en criosueño frente a 32,9 %.
  Quien está en criosueño tiene gasto total 0 sin excepción.
- Los cinco gastos son muy asimétricos y entre el 61 % y el 64 % de los pasajeros no gasta nada;
  conviene aplicar `log1p` y crear `NoSpend` (78,6 % de transportados entre quienes no gastan).
- Influyen también `HomePlanet` (Europa 65,9 %), `Deck` y `Side`.
- Todos los pasajeros de un mismo grupo comparten `HomePlanet`, lo que sirve para imputar.

El detalle está en `notebooks/01_eda.ipynb`.

## Equipo

- Daniel Díaz Nogales
- Jose Javier Escudero Gómez
- Catalina Ntongono Ondo Bindang
- Alejandro Tapia Martínez

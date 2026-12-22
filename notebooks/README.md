# Notebooks

Cada notebook tiene un responsable y **solo lo edita esa persona**: Git no sabe mezclar dos
versiones de un `.ipynb`.

| Notebook | Rol | Responsable |
|---|---|---|
| `01_eda.ipynb` | A · Datos y EDA | Alejandro Tapia Martínez |
| `02_preprocessing.ipynb` | B · Preprocesado (y `src/preprocessing.py`) | Catalina Ntongono Ondo Bindang |
| `03_models_linear.ipynb` | C · Regresión logística, KNN, SVM | Jose Javier Escudero Gómez |
| `04_models_trees.ipynb` | D · Árbol, Random Forest, Gradient Boosting | Daniel Díaz Nogales |
| `05_evaluation.ipynb` | Todos · Comparativa, errores y envío a Kaggle | Todos |

Para usar el código común desde un notebook:

```python
import sys
sys.path.append("..")
from src.data import load_data, get_cv, RANDOM_STATE
from src.preprocessing import build_preprocessor
```

Los notebooks 03 y 04 entrenan cada modelo con `src.evaluation.evaluate_model()`: hace el
GridSearchCV con la validación común y guarda `results/metrics_<modelo>.csv` con las columnas
`model, params, cv_accuracy_mean, cv_accuracy_std, f1, roc_auc`. El 05 los junta con
`load_all_metrics()`. Las figuras van a `results/figures/`.
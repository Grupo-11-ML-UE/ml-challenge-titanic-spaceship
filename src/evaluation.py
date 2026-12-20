"""Optimización y registro de métricas común para los notebooks de modelos (03 y 04).

Todos los modelos pasan por evaluate_model(): misma validación cruzada, mismas métricas y
mismo formato de CSV, así el notebook 05 puede compararlos sin volver a entrenar.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from src.data import get_cv
from src.preprocessing import build_preprocessor

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def make_pipeline(model):
    """Preprocesado común + modelo. El preprocesado se ajusta dentro de cada fold (sin leakage)."""
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def evaluate_model(name, model, param_grid, X, y, scoring="accuracy"):
    """Busca los mejores hiperparámetros, mide el modelo y guarda results/metrics_<name>.csv.

    - param_grid usa el prefijo "model__" (p. ej. {"model__C": [0.1, 1, 10]}), porque el
      modelo es el paso "model" del Pipeline.
    - Ojo: las métricas se calculan con los mismos folds con los que se eligieron los
      hiperparámetros, así que son algo optimistas. Para comparar modelos entre sí vale;
      la prueba de verdad es el envío a Kaggle.
    """
    search = GridSearchCV(make_pipeline(model), param_grid, cv=get_cv(), scoring=scoring, n_jobs=-1)
    search.fit(X, y)

    # Métricas del mejor modelo con la validación cruzada común
    scores = cross_validate(
        search.best_estimator_, X, y, cv=get_cv(), scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1
    )
    row = {
        "model": name,
        "params": json.dumps(search.best_params_, default=str),
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "cv_accuracy_std": scores["test_accuracy"].std(),
        "f1": scores["test_f1"].mean(),
        "roc_auc": scores["test_roc_auc"].mean(),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(RESULTS_DIR / f"metrics_{name}.csv", index=False)
    return search, row


def load_all_metrics():
    """Junta todos los results/metrics_*.csv en una tabla, ordenada por accuracy."""
    files = sorted(RESULTS_DIR.glob("metrics_*.csv"))
    if not files:
        return pd.DataFrame()
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return table.sort_values("cv_accuracy_mean", ascending=False).reset_index(drop=True)

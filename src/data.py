"""Carga de datos común para todos los notebooks.

Todos cargan los datos con estas funciones, así trabajamos exactamente con el mismo
conjunto y la misma partición de validación cruzada.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

# Semilla común: el enunciado exige que todo sea reproducible
RANDOM_STATE = 42

# Columna objetivo: si el pasajero fue transportado a otra dimensión (True/False)
TARGET = "Transported"

# Carpeta data/ en la raíz del repo, sea cual sea el notebook desde el que se llame
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_data():
    """Devuelve X (variables) e y (objetivo) a partir de train.csv."""
    df = pd.read_csv(DATA_DIR / "train.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)  # 1 = transportado, 0 = no
    return X, y


def load_test():
    """Devuelve test.csv (sin objetivo). Solo se usa para generar el envío a Kaggle."""
    return pd.read_csv(DATA_DIR / "test.csv")


def get_cv():
    """Validación cruzada común: 5 folds estratificados con la misma semilla para todos."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

"""Preprocesado común (responsable: rol B).

Regla del grupo: la firma de build_preprocessor() no cambia. Se puede mejorar lo de
dentro y los modelos se vuelven a ejecutar sin tocar nada más.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Versión básica: columnas tal y como vienen en el CSV
NUMERIC_FEATURES = ["Age", "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CATEGORICAL_FEATURES = ["HomePlanet", "CryoSleep", "Destination", "VIP"]


def build_preprocessor():
    """Devuelve el ColumnTransformer que va como primer paso de cada Pipeline.

    Al ir dentro del Pipeline, la imputación y el escalado se ajustan solo con la parte
    de entrenamiento de cada fold, y así no hay data leakage.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # nulos numéricos -> mediana
        ("scale", StandardScaler()),                   # misma escala para todas
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),  # nulos -> valor más frecuente
        ("onehot", OneHotEncoder(handle_unknown="ignore")),   # categorías -> columnas 0/1
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])

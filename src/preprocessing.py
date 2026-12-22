"""Preprocesado común (responsable: rol B).

Regla del grupo: la firma de build_preprocessor() no cambia. Se puede mejorar lo de
dentro y los modelos se vuelven a ejecutar sin tocar nada más.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import RANDOM_STATE

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
LOG_SPEND_COLS = ["RoomService_log", "FoodCourt_log", "ShoppingMall_log", "Spa_log", "VRDeck_log"]

NUMERIC_FEATURES = [
    "Age", "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck",
    "CabinNum", "GroupSize", "TotalSpend",
    "RoomService_log", "FoodCourt_log", "ShoppingMall_log", "Spa_log", "VRDeck_log", "TotalSpend_log"
]

CATEGORICAL_FEATURES = [
    "HomePlanet", "CryoSleep", "Destination", "VIP",
    "Deck", "Side", "SpendCluster"
]


class CrearVariables(BaseEstimator, TransformerMixin):
    """Añade las columnas nuevas (Cabin, grupo, gastos en log y clúster de gasto)."""

    def _preparar_columnas(self, X):
        df = X.copy()

        # Si está en CryoSleep, los gastos nulos son 0
        df.loc[df["CryoSleep"] == True, SPEND_COLS] = df.loc[df["CryoSleep"] == True, SPEND_COLS].fillna(0)

        # Separar Cabin en Deck, CabinNum y Side
        cabin = df["Cabin"].str.split("/", expand=True)
        df["Deck"] = cabin[0]
        df["CabinNum"] = pd.to_numeric(cabin[1], errors="coerce")
        df["Side"] = cabin[2]

        # Tamaño del grupo
        grupo = df["PassengerId"].str.split("_").str[0]
        df["GroupSize"] = grupo.map(grupo.value_counts())

        # Gasto total y log1p de cada gasto
        df["TotalSpend"] = df[SPEND_COLS].sum(axis=1)
        for col in SPEND_COLS + ["TotalSpend"]:
            df[f"{col}_log"] = np.log1p(df[col])

        return df

    def fit(self, X, y=None):
        df = self._preparar_columnas(X)
        gastos_log = df[LOG_SPEND_COLS].fillna(0)

        self.scaler_ = StandardScaler()
        gastos_escalados = self.scaler_.fit_transform(gastos_log)

        self.kmeans_ = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
        self.kmeans_.fit(gastos_escalados)
        return self

    def transform(self, X):
        df = self._preparar_columnas(X)
        gastos_log = df[LOG_SPEND_COLS].fillna(0)

        gastos_escalados = self.scaler_.transform(gastos_log)
        df["SpendCluster"] = self.kmeans_.predict(gastos_escalados).astype(str)
        self.feature_names_out_ = df.columns.to_numpy()
        return df

    def get_feature_names_out(self, input_features=None):
        """Nombres de las columnas de salida, para dibujar el árbol y ver importancias."""
        return self.feature_names_out_


def build_preprocessor():
    """Devuelve el preprocesado completo listo para usar en cualquier modelo."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    columnas = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("nuevas_variables", CrearVariables()),
        ("columnas", columnas),
    ])

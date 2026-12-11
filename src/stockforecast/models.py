"""Model definitions.

All models predict the next daily log return. ``naive`` is the
"price never changes" baseline, ``mean`` is the historical mean return,
and ``ar1`` is an AR(1) model on the latest return. The remaining models
are supervised regressors on the full feature set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AR1_FEATURE = "return_1"


class NaiveModel:
    """Predict a zero return: tomorrow's close equals today's close."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> NaiveModel:
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class MeanReturnModel:
    """Predict the training-sample mean daily return."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> MeanReturnModel:
        self.constant_ = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.constant_, dtype=float)


class AR1Model:
    """AR(1) on the most recent return, fit by ordinary least squares."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> AR1Model:
        if AR1_FEATURE not in X.columns:
            raise ValueError(f"AR1Model requires the {AR1_FEATURE!r} feature.")
        self.model_ = LinearRegression().fit(X[[AR1_FEATURE]], y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X[[AR1_FEATURE]])


def _ridge() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]
    )


def _hgb() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )


def _random_forest() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=3,
        max_features=0.5,
        n_jobs=-1,
        random_state=42,
    )


class EnsembleModel:
    """Simple average of ridge and histogram gradient boosting."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> EnsembleModel:
        self.ridge_ = _ridge().fit(X, y)
        self.hgb_ = _hgb().fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return 0.5 * self.ridge_.predict(X) + 0.5 * self.hgb_.predict(X)


MODEL_BUILDERS = {
    "naive": lambda: NaiveModel(),
    "mean": lambda: MeanReturnModel(),
    "ar1": lambda: AR1Model(),
    "ridge": lambda: _ridge(),
    "hgb": lambda: _hgb(),
    "rf": lambda: _random_forest(),
    "ensemble": lambda: EnsembleModel(),
}

MODEL_NAMES = tuple(MODEL_BUILDERS)

MODEL_DESCRIPTIONS = {
    "naive": "Persistent price (zero return)",
    "mean": "Historical mean daily return",
    "ar1": "AR(1) on the latest return",
    "ridge": "Ridge regression on all features",
    "hgb": "Histogram gradient boosting",
    "rf": "Random forest",
    "ensemble": "Average of ridge and gradient boosting",
}


def get_model(name: str):
    """Return a fresh, unfitted estimator for ``name``."""

    try:
        return MODEL_BUILDERS[name]()
    except KeyError as exc:
        choices = ", ".join(MODEL_NAMES)
        raise ValueError(f"Unknown model {name!r}. Choose from: {choices}") from exc


def fit_model(name: str, X: pd.DataFrame, y: np.ndarray):
    """Fit and return the model called ``name``."""

    return get_model(name).fit(X, y)
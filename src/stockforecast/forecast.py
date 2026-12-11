"""Train, persist, and apply models."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import models_dir
from .data import DataError, get_prices
from .features import build_dataset, build_features
from .models import fit_model


class ModelNotFound(RuntimeError):
    """Raised when a persisted model or its metadata is missing."""


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", value.upper())


def _paths(ticker: str, model_name: str, directory: str | Path | None = None):
    root = Path(directory or models_dir())
    base = f"{_safe_name(ticker)}_{model_name}"
    return root / f"{base}.joblib", root / f"{base}.json"


def save_model(model, metadata: dict, directory: str | Path | None = None) -> Path:
    """Persist a fitted model and its JSON metadata."""

    model_path, meta_path = _paths(
        metadata["ticker"], metadata["model"], directory
    )
    root = model_path.parent
    root.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2, default=str))
    return model_path


def load_model(
    ticker: str,
    model_name: str,
    directory: str | Path | None = None,
) -> tuple[object, dict]:
    """Load a fitted model and its metadata."""

    model_path, meta_path = _paths(ticker, model_name, directory)
    if not model_path.exists() or not meta_path.exists():
        raise ModelNotFound(
            f"Model for {ticker.upper()}/{model_name} not found at {model_path}. "
            "Train it first with the CLI or POST /api/train."
        )
    try:
        model = joblib.load(model_path)
        metadata = json.loads(meta_path.read_text())
    except Exception as exc:
        raise ModelNotFound(f"Could not load model {model_path}: {exc}") from exc
    return model, metadata


def fit_and_save_model(
    df: pd.DataFrame,
    ticker: str,
    model_name: str,
    start: str | None = None,
    directory: str | Path | None = None,
) -> tuple[object, dict, Path]:
    """Fit on all available labeled rows and persist the model."""

    data = build_dataset(df)
    if start is not None:
        data = data.loc[data.index >= pd.Timestamp(start)]
    if len(data) < 100:
        raise DataError(f"Not enough labeled rows to train {model_name}: got {len(data)}.")

    features = data.drop(columns="target")
    target = data["target"].to_numpy(dtype=float)
    model = fit_model(model_name, features, target)

    metadata = {
        "ticker": ticker.upper(),
        "model": model_name,
        "trained_at": datetime.now(UTC).isoformat(),
        "n_rows": int(len(data)),
        "last_date": data.index[-1].date().isoformat(),
        "feature_names": list(features.columns),
    }
    path = save_model(model, metadata, directory)
    return model, metadata, path


def get_or_load_model(
    df: pd.DataFrame,
    ticker: str,
    model_name: str,
    refit: bool = False,
    directory: str | Path | None = None,
) -> tuple[object, dict, bool]:
    """Load a persisted model, or fit and save one if needed.

    Returns ``(model, metadata, trained)``.
    """

    if not refit:
        try:
            model, metadata = load_model(ticker, model_name, directory)
            return model, metadata, False
        except ModelNotFound:
            pass

    model, metadata, _ = fit_and_save_model(df, ticker, model_name, directory=directory)
    return model, metadata, True


def forecast_prices(
    df: pd.DataFrame,
    model,
    feature_names: list[str],
    horizon: int,
) -> pd.DataFrame:
    """Recursively forecast prices for ``horizon`` business days.

    Multi-step forecasts feed predicted returns back into the feature
    pipeline, so uncertainty compounds. Treat them as scenarios, not guarantees.
    """

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    if horizon > 252:
        raise ValueError("horizon must be at most 252 days.")

    work = df.sort_index().copy()
    last_close = float(work["Close"].iloc[-1])
    rows = []

    for _ in range(horizon):
        features = build_features(work)
        if features.empty:
            raise DataError("Not enough history to generate features.")
        missing = [name for name in feature_names if name not in features.columns]
        if missing:
            raise DataError(f"Missing feature column(s): {', '.join(missing)}")
        latest = features.iloc[[-1]][feature_names]
        if latest.isna().any().any():
            raise DataError(
                "The latest feature row contains missing values; the history is too short."
            )
        predicted_log_return = float(np.asarray(model.predict(latest)).reshape(-1)[0])
        next_close = last_close * math.exp(predicted_log_return)
        next_date = work.index[-1] + pd.offsets.BDay(1)
        while next_date in work.index:
            next_date += pd.offsets.BDay(1)

        new_row = pd.DataFrame(
            [
                {
                    "Open": next_close,
                    "High": next_close * 1.004,
                    "Low": next_close * 0.996,
                    "Close": next_close,
                    "Volume": float(work["Volume"].iloc[-1]),
                }
            ],
            index=pd.DatetimeIndex([next_date], name=work.index.name),
        )
        work = pd.concat([work, new_row])
        last_close = next_close
        rows.append(
            {
                "date": next_date,
                "predicted_log_return": predicted_log_return,
                "predicted_close": next_close,
            }
        )

    forecasts = pd.DataFrame(rows)
    forecasts["predicted_simple_return"] = np.expm1(forecasts["predicted_log_return"])
    return forecasts


def run_forecast(
    ticker: str,
    horizon: int = 5,
    model_name: str = "ensemble",
    start: str | None = None,
    refit: bool = False,
    directory: str | Path | None = None,
    csv: str | Path | None = None,
) -> tuple[pd.DataFrame, object, dict, pd.DataFrame, bool]:
    """Fetch data, ensure a model exists, and forecast prices."""

    data = get_prices(ticker=ticker, csv=csv, start=start or "2018-01-01")
    model, metadata, trained = get_or_load_model(
        data, ticker, model_name, refit=refit, directory=directory
    )
    forecasts = forecast_prices(data, model, metadata["feature_names"], horizon)
    return data, model, metadata, forecasts, trained
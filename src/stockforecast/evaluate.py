"""Walk-forward evaluation and trading metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import build_dataset
from .models import MODEL_NAMES, fit_model, get_model


@dataclass
class BacktestResult:
    ticker: str
    model: str
    predictions: pd.DataFrame
    metrics: dict

    def to_dict(self) -> dict:
        return {"ticker": self.ticker, "model": self.model, "metrics": self.metrics}


def _cagr(equity: np.ndarray) -> float:
    if len(equity) < 2 or equity[-1] <= 0:
        return 0.0
    years = len(equity) / 252.0
    return float(equity[-1] ** (1.0 / years) - 1.0)


def _volatility(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns, ddof=1) * np.sqrt(252.0))


def _sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std == 0:
        return 0.0
    return float(np.mean(returns) / std * np.sqrt(252.0))


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1.0
    return float(np.min(drawdown))


def metrics_from_predictions(predictions: pd.DataFrame, cost_bps: float = 5.0) -> dict:
    """Compute return, direction, price, and strategy metrics."""

    required = {"actual_log_return", "predicted_log_return", "close_t", "close_next"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction column(s): {', '.join(sorted(missing))}")
    if predictions.empty:
        raise ValueError("Cannot score an empty prediction set.")

    actual_log = predictions["actual_log_return"].to_numpy(dtype=float)
    predicted_log = predictions["predicted_log_return"].to_numpy(dtype=float)
    close_t = predictions["close_t"].to_numpy(dtype=float)
    close_next = predictions["close_next"].to_numpy(dtype=float)

    actual_simple = np.expm1(actual_log)
    rmse = float(np.sqrt(np.mean((predicted_log - actual_log) ** 2)))
    mae = float(np.mean(np.abs(predicted_log - actual_log)))

    if np.all(predicted_log == 0.0):
        directional_accuracy = None
    else:
        directional_accuracy = float(np.mean(np.sign(predicted_log) == np.sign(actual_log)))

    up_day_rate = float(np.mean(actual_log > 0))

    price_actual = close_next
    price_predicted = close_t * np.exp(predicted_log)

    position = (predicted_log > 0).astype(float)
    position_change = np.diff(np.r_[0.0, position])
    cost = (cost_bps / 10_000.0) * np.abs(position_change)
    strategy_returns = position * actual_simple - cost
    strategy_equity = np.cumprod(1.0 + strategy_returns)
    buy_hold_equity = np.cumprod(1.0 + actual_simple)

    return {
        "n_observations": int(len(predictions)),
        "rmse_log_return": rmse,
        "mae_log_return": mae,
        "rmse_bp": rmse * 10_000.0,
        "mae_bp": mae * 10_000.0,
        "directional_accuracy": directional_accuracy,
        "up_day_rate": up_day_rate,
        "directional_edge_vs_always_long": (
            None
            if directional_accuracy is None
            else directional_accuracy - up_day_rate
        ),
        "mean_bias_log_return": float(np.mean(predicted_log - actual_log)),
        "price_rmse": float(np.sqrt(np.mean((price_predicted - price_actual) ** 2))),
        "price_mae": float(np.mean(np.abs(price_predicted - price_actual))),
        "strategy_cagr": _cagr(strategy_equity),
        "buy_hold_cagr": _cagr(buy_hold_equity),
        "strategy_volatility": _volatility(strategy_returns),
        "buy_hold_volatility": _volatility(actual_simple),
        "strategy_sharpe": _sharpe(strategy_returns),
        "buy_hold_sharpe": _sharpe(actual_simple),
        "strategy_max_drawdown": _max_drawdown(strategy_equity),
        "buy_hold_max_drawdown": _max_drawdown(buy_hold_equity),
        "trades": int(np.sum(position_change != 0)),
        "exposure": float(np.mean(position)),
        "cost_bps": float(cost_bps),
    }


def walk_forward(
    df: pd.DataFrame,
    model_name: str,
    ticker: str | None = None,
    start: str | None = None,
    test_days: int = 750,
    initial_train: int = 1000,
    refit_every: int = 21,
    cost_bps: float = 5.0,
    folds: int = 1,
) -> BacktestResult:
    """Run an expanding-window walk-forward backtest.

    The first ``initial_train`` rows are used to fit the initial model. The
    test set is the final ``test_days`` rows. The model is refit every
    ``refit_every`` steps using only data available before each prediction.

    ``folds`` splits the test window into contiguous blocks for reporting.
    It does not change model fitting or predictions; it only adds a ``fold``
    column and enables per-fold metrics.
    """

    if model_name not in MODEL_NAMES:
        get_model(model_name)  # raises a helpful error
    if test_days <= 0:
        raise ValueError("test_days must be positive.")
    if initial_train <= 0:
        raise ValueError("initial_train must be positive.")
    if refit_every <= 0:
        raise ValueError("refit_every must be positive.")
    if folds <= 0:
        raise ValueError("folds must be positive.")

    data = build_dataset(df)
    if start is not None:
        data = data.loc[data.index >= pd.Timestamp(start)]
    n_rows = len(data)
    if n_rows < test_days + initial_train:
        raise ValueError(
            f"Not enough observations: need {test_days + initial_train} "
            f"(test_days + initial_train), got {n_rows}. Use a longer history "
            "or smaller windows."
        )

    test_start = n_rows - test_days
    features = data.drop(columns="target")
    target = data["target"].to_numpy(dtype=float)
    close_t = df["Close"].astype(float).reindex(data.index).to_numpy(dtype=float)
    close_next = df["Close"].astype(float).shift(-1).reindex(data.index).to_numpy(dtype=float)

    predictions = np.empty(test_days, dtype=float)
    model = None
    for step, index in enumerate(range(test_start, n_rows)):
        if step % refit_every == 0:
            model = fit_model(model_name, features.iloc[:index], target[:index])
        predictions[step] = float(np.asarray(model.predict(features.iloc[[index]])).reshape(-1)[0])

    pred_df = pd.DataFrame(
        {
            "actual_log_return": target[test_start:],
            "predicted_log_return": predictions,
            "close_t": close_t[test_start:],
            "close_next": close_next[test_start:],
        },
        index=data.index[test_start:],
    )
    pred_df.index.name = "date"
    fold_ids = np.minimum(np.arange(test_days) * folds // test_days, folds - 1) + 1
    pred_df["fold"] = fold_ids

    metrics = metrics_from_predictions(pred_df, cost_bps=cost_bps)
    return BacktestResult(
        ticker=ticker or "unknown",
        model=model_name,
        predictions=pred_df,
        metrics=metrics,
    )


def fold_metrics(result: BacktestResult) -> pd.DataFrame:
    """Score each contiguous fold in a backtest separately."""

    if "fold" not in result.predictions.columns:
        return pd.DataFrame()
    rows = []
    for fold, group in result.predictions.groupby("fold", sort=True):
        metrics = metrics_from_predictions(group, cost_bps=result.metrics["cost_bps"])
        rows.append(
            {
                "fold": int(fold),
                "start": group.index[0].date().isoformat(),
                "end": group.index[-1].date().isoformat(),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def fold_summary(fold_df: pd.DataFrame) -> dict:
    """Aggregate fold-level directional accuracy and error into one row."""

    if fold_df.empty:
        return {}

    directional = fold_df["directional_accuracy"].dropna()
    return {
        "n_folds": int(len(fold_df)),
        "directional_accuracy_mean": float(directional.mean()) if len(directional) else None,
        "directional_accuracy_std": (
            float(directional.std(ddof=1)) if len(directional) > 1 else 0.0
        ),
        "directional_accuracy_min": float(directional.min()) if len(directional) else None,
        "directional_accuracy_max": float(directional.max()) if len(directional) else None,
        "rmse_bp_mean": float(fold_df["rmse_bp"].mean()),
        "strategy_cagr_mean": float(fold_df["strategy_cagr"].mean()),
    }


def compare_models(
    df: pd.DataFrame,
    models: list[str] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Backtest every requested model on identical walk-forward folds."""

    selected = list(models or MODEL_NAMES)
    for name in selected:
        get_model(name)
    results = [walk_forward(df, name, **kwargs) for name in selected]
    rows = [{"model": result.model, **result.metrics} for result in results]
    return pd.DataFrame(rows)
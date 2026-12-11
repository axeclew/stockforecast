from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stockforecast.evaluate import (
    compare_models,
    fold_metrics,
    fold_summary,
    metrics_from_predictions,
    walk_forward,
)


def test_walk_forward_output_and_metrics(prices):
    result = walk_forward(
        prices,
        "hgb",
        test_days=120,
        initial_train=200,
        refit_every=10,
        cost_bps=5.0,
    )

    assert len(result.predictions) == 120
    assert result.metrics["n_observations"] == 120
    assert 0.0 <= result.metrics["directional_accuracy"] <= 1.0
    assert np.isfinite(result.metrics["strategy_cagr"])
    assert np.isfinite(result.metrics["buy_hold_cagr"])
    assert result.metrics["trades"] >= 0


def test_naive_has_no_directional_accuracy(prices):
    result = walk_forward(
        prices,
        "naive",
        test_days=120,
        initial_train=200,
        refit_every=20,
    )
    assert result.metrics["directional_accuracy"] is None


def test_compare_models_uses_identical_folds(prices):
    table = compare_models(
        prices,
        models=["naive", "mean", "ridge"],
        test_days=120,
        initial_train=200,
        refit_every=20,
    )

    assert list(table["model"]) == ["naive", "mean", "ridge"]
    assert (table["n_observations"] == 120).all()


def test_metrics_perfect_predictions():
    index = pd.date_range("2021-01-01", periods=50, freq="B")
    actual = np.full(50, 0.001)
    frame = pd.DataFrame(
        {
            "actual_log_return": actual,
            "predicted_log_return": actual.copy(),
            "close_t": np.linspace(100, 105, 50),
            "close_next": np.linspace(100, 105, 50) * np.exp(actual),
        },
        index=index,
    )

    metrics = metrics_from_predictions(frame)

    assert metrics["rmse_log_return"] == pytest.approx(0.0)
    assert metrics["directional_accuracy"] == 1.0
    assert metrics["up_day_rate"] == 1.0
    assert metrics["strategy_cagr"] > 0


def test_walk_forward_requires_enough_history(prices):
    with pytest.raises(ValueError, match="Not enough observations"):
        walk_forward(prices, "ridge", test_days=400, initial_train=300)


def test_walk_forward_folds_are_contiguous_and_scored(prices):
    result = walk_forward(
        prices,
        "ridge",
        test_days=120,
        initial_train=200,
        refit_every=20,
        folds=4,
    )

    assert set(result.predictions["fold"]) == {1, 2, 3, 4}
    folds = fold_metrics(result)
    assert len(folds) == 4
    assert folds["n_observations"].sum() == 120
    assert folds["fold"].is_unique

    summary = fold_summary(folds)
    assert summary["n_folds"] == 4
    assert 0.0 <= summary["directional_accuracy_mean"] <= 1.0
    assert summary["rmse_bp_mean"] > 0
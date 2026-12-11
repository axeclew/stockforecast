"""Plot generation for backtest results."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import BacktestResult


def _equity_curves(result: BacktestResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    predictions = result.predictions
    actual_simple = np.expm1(predictions["actual_log_return"].to_numpy(dtype=float))
    position = (predictions["predicted_log_return"] > 0).astype(float)
    change = np.diff(np.r_[0.0, position])
    cost = (result.metrics.get("cost_bps", 5.0) / 10_000.0) * np.abs(change)
    strategy_returns = position * actual_simple - cost
    strategy_equity = np.cumprod(1.0 + strategy_returns)
    buy_hold_equity = np.cumprod(1.0 + actual_simple)
    return strategy_equity, buy_hold_equity, actual_simple


def make_backtest_figure(result: BacktestResult):
    strategy_equity, buy_hold_equity, _ = _equity_curves(result)
    dates = result.predictions.index

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=120)

    axis = axes[0]
    axis.plot(dates, strategy_equity, label="Model strategy (long/flat)", linewidth=1.8)
    axis.plot(dates, buy_hold_equity, label="Buy & hold", linewidth=1.8, alpha=0.85)
    axis.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
    axis.set_title("Equity curve (test period)")
    axis.set_ylabel("Growth of $1")
    axis.legend(frameon=False, fontsize=9)
    axis.grid(alpha=0.25)

    axis = axes[1]
    actual_bps = result.predictions["actual_log_return"].to_numpy(dtype=float) * 10_000
    predicted_bps = result.predictions["predicted_log_return"].to_numpy(dtype=float) * 10_000
    axis.scatter(actual_bps, predicted_bps, s=10, alpha=0.45, edgecolors="none")
    limit = float(np.percentile(np.r_[actual_bps, predicted_bps], 99))
    axis.plot([-limit, limit], [-limit, limit], color="black", linewidth=1, linestyle="--")
    axis.set_xlabel("Actual next-day return (bps)")
    axis.set_ylabel("Predicted next-day return (bps)")
    axis.set_title("Predictions vs. actuals")
    axis.grid(alpha=0.25)

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def save_backtest_plot(result: BacktestResult, path: str | Path) -> Path:
    """Save a two-panel backtest figure and return its path."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = make_backtest_figure(result)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def backtest_png(result: BacktestResult) -> bytes:
    """Render a backtest figure to an in-memory PNG byte string."""

    fig = make_backtest_figure(result)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    return buffer.getvalue()
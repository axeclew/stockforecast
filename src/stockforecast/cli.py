"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import __version__
from .config import (
    DEFAULT_COST_BPS,
    DEFAULT_INITIAL_TRAIN,
    DEFAULT_MODEL,
    DEFAULT_REFIT_EVERY,
    DEFAULT_START,
    DEFAULT_TEST_DAYS,
    DEFAULT_TICKER,
    ensure_dirs,
)
from .data import DataError, get_prices
from .evaluate import fold_metrics, fold_summary, walk_forward
from .forecast import fit_and_save_model, run_forecast
from .models import MODEL_DESCRIPTIONS, MODEL_NAMES, get_model
from .report import save_backtest_plot


def _parse_models(raw: str) -> list[str]:
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        raise ValueError("At least one model must be provided.")
    for name in names:
        get_model(name)
    return names


def _fmt(value: float | None, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        if math.isnan(float(value)):
            return "n/a"
    except (TypeError, ValueError):
        return str(value)
    return f"{float(value):.{digits}f}{suffix}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stockforecast",
        description="Forecast daily stock returns and backtest them honestly.",
    )
    parser.add_argument("--version", action="version", version=f"stockforecast {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data = subparsers.add_parser("data", help="Download or inspect price data")
    data.add_argument("--ticker", default=DEFAULT_TICKER)
    data.add_argument("--start", default=DEFAULT_START)
    data.add_argument("--end")
    data.add_argument("--csv", help="Read from a local CSV instead of downloading")
    data.add_argument("--out", help="Save cleaned OHLCV data to this CSV")
    data.set_defaults(func=_cmd_data)

    backtest = subparsers.add_parser(
        "backtest", help="Walk-forward backtest one or more models"
    )
    backtest.add_argument("--ticker", default=DEFAULT_TICKER)
    backtest.add_argument("--start", default=DEFAULT_START)
    backtest.add_argument("--test-days", type=int, default=DEFAULT_TEST_DAYS)
    backtest.add_argument("--initial-train", type=int, default=DEFAULT_INITIAL_TRAIN)
    backtest.add_argument("--refit-every", type=int, default=DEFAULT_REFIT_EVERY)
    backtest.add_argument(
        "--folds",
        type=int,
        default=1,
        help="Split the test window into N contiguous folds for robustness reporting",
    )
    backtest.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    backtest.add_argument(
        "--models",
        default=",".join(MODEL_NAMES),
        help=f"Comma-separated models. Choices: {', '.join(MODEL_NAMES)}",
    )
    backtest.add_argument("--csv", help="Read from a local CSV instead of downloading")
    backtest.add_argument("--json", help="Write full metrics to this JSON file")
    backtest.add_argument("--plot", help="Save a two-panel PNG for this model")
    backtest.add_argument(
        "--plot-model",
        default="",
        help="Model used for the plot (default: ensemble if present, else the first)",
    )
    backtest.set_defaults(func=_cmd_backtest)

    forecast = subparsers.add_parser("forecast", help="Forecast future prices")
    forecast.add_argument("--ticker", default=DEFAULT_TICKER)
    forecast.add_argument("--days", type=int, default=5)
    forecast.add_argument("--model", default=DEFAULT_MODEL)
    forecast.add_argument("--start", default=DEFAULT_START)
    forecast.add_argument("--refit", action="store_true", help="Retrain even if a model exists")
    forecast.add_argument("--csv", help="Read from a local CSV instead of downloading")
    forecast.add_argument("--out", help="Save forecasts to this CSV")
    forecast.set_defaults(func=_cmd_forecast)

    train = subparsers.add_parser("train", help="Train and persist a model")
    train.add_argument("--ticker", default=DEFAULT_TICKER)
    train.add_argument("--model", default=DEFAULT_MODEL)
    train.add_argument("--start", default=DEFAULT_START)
    train.set_defaults(func=_cmd_train)

    models = subparsers.add_parser("models", help="List available models")
    models.set_defaults(func=_cmd_models)

    return parser


def _cmd_data(args: argparse.Namespace) -> int:
    ensure_dirs()
    df = get_prices(ticker=args.ticker, csv=args.csv, start=args.start, end=args.end)
    label = args.csv or args.ticker
    print(f"{label}: {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}")
    print("\nLast five rows:")
    print(df.tail().to_string())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out)
        print(f"\nSaved cleaned data to {args.out}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    ensure_dirs()
    models = _parse_models(args.models)
    df = get_prices(ticker=args.ticker, csv=args.csv, start=args.start)
    results = [
        walk_forward(
            df,
            name,
            ticker=args.ticker,
            start=args.start,
            test_days=args.test_days,
            initial_train=args.initial_train,
            refit_every=args.refit_every,
            cost_bps=args.cost_bps,
            folds=args.folds,
        )
        for name in models
    ]

    rows = []
    for result in results:
        row = dict(result.metrics)
        row["model"] = result.model
        rows.append(row)
    table = pd.DataFrame(rows)
    table = table.sort_values(
        "directional_accuracy", ascending=False, na_position="last"
    ).reset_index(drop=True)

    print(f"\n{args.ticker}: walk-forward backtest")
    print(
        f"Test window: last {args.test_days} sessions | "
        f"initial train: {args.initial_train} | refit every {args.refit_every} days | "
        f"cost: {args.cost_bps:g} bps per trade"
    )
    print()
    header = (
        f"{'model':<10} {'direction':>9} {'rmse(bp)':>10} {'mae(bp)':>9} "
        f"{'strat CAGR':>12} {'BH CAGR':>10} {'sharpe':>7} {'trades':>7}"
    )
    print(header)
    print("-" * len(header))
    for _, row in table.iterrows():
        print(
            f"{row['model']:<10} "
            f"{_fmt(row['directional_accuracy'], 3):>9} "
            f"{_fmt(row['rmse_bp'], 1):>10} "
            f"{_fmt(row['mae_bp'], 1):>9} "
            f"{_fmt(row['strategy_cagr'], 4):>12} "
            f"{_fmt(row['buy_hold_cagr'], 4):>10} "
            f"{_fmt(row['strategy_sharpe'], 2):>7} "
            f"{int(row['trades']):>7}"
        )

    print(
        "\nDirection accuracy is the share of days whose predicted sign matches "
        "the actual sign; 0.50 is a coin flip.\n"
        "The strategy is long when the predicted return is positive, otherwise flat, "
        "with costs applied to position changes."
    )

    fold_analysis = None
    if args.folds > 1:
        fold_analysis = {}
        print(
            f"\nFold robustness ({args.folds} contiguous test folds, "
            "predictions unchanged):"
        )
        header = (
            f"{'model':<10} {'mean':>7} {'std':>7} {'min':>7} {'max':>7} {'folds':>6}"
        )
        print(header)
        print("-" * len(header))
        for result in results:
            folds = fold_metrics(result)
            summary = fold_summary(folds)
            fold_analysis[result.model] = {
                "summary": summary,
                "folds": folds.to_dict("records"),
            }
            print(
                f"{result.model:<10} "
                f"{_fmt(summary.get('directional_accuracy_mean'), 3):>7} "
                f"{_fmt(summary.get('directional_accuracy_std'), 3):>7} "
                f"{_fmt(summary.get('directional_accuracy_min'), 3):>7} "
                f"{_fmt(summary.get('directional_accuracy_max'), 3):>7} "
                f"{summary.get('n_folds', 0):>6}"
            )

    if args.json:
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "ticker": args.ticker,
            "parameters": {
                "start": args.start,
                "test_days": args.test_days,
                "initial_train": args.initial_train,
                "refit_every": args.refit_every,
                "cost_bps": args.cost_bps,
                "models": models,
                "folds": args.folds,
            },
            "results": {result.model: result.metrics for result in results},
            "fold_analysis": fold_analysis,
        }
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str))
        print(f"\nSaved metrics to {path}")

    if args.plot:
        plot_model = args.plot_model or (
            "ensemble" if "ensemble" in models else models[0]
        )
        result = next(item for item in results if item.model == plot_model)
        path = save_backtest_plot(result, args.plot)
        print(f"Saved plot to {path}")
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    ensure_dirs()
    data, _model, meta, forecasts, trained = run_forecast(
        ticker=args.ticker,
        horizon=args.days,
        model_name=args.model,
        start=args.start,
        refit=args.refit,
        csv=args.csv,
    )
    if trained:
        print(f"Trained a new {args.model} model and saved it.")
    print(
        f"\n{args.ticker.upper()} · {args.model} · "
        f"data through {data.index[-1].date()} · "
        f"last close ${float(data['Close'].iloc[-1]):.2f}"
    )
    print(f"Model trained on {meta['n_rows']:,} rows "
          f"(trained {meta['trained_at']}).")
    display = forecasts.copy()
    display["predicted_simple_return"] = display["predicted_simple_return"] * 100
    display.columns = [
        "Date",
        "Predicted log return",
        "Predicted close",
        "Predicted simple return (%)",
    ]
    print()
    print(display.to_string(index=False, formatters={
        "Predicted log return": lambda value: f"{value:+.5f}",
        "Predicted close": lambda value: f"${value:,.2f}",
        "Predicted simple return (%)": lambda value: f"{value:+.3f}%",
    }))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        forecasts.to_csv(path, index=False)
        print(f"\nSaved forecasts to {path}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    ensure_dirs()
    df = get_prices(ticker=args.ticker, start=args.start)
    _model, meta, path = fit_and_save_model(df, args.ticker, args.model, start=args.start)
    print(
        f"Trained {args.model} on {meta['n_rows']:,} rows "
        f"through {meta['last_date']}."
    )
    print(f"Saved model to {path}")
    return 0


def _cmd_models(_args: argparse.Namespace) -> int:
    print(f"{'model':<10} description")
    print("-" * 70)
    for name in MODEL_NAMES:
        print(f"{name:<10} {MODEL_DESCRIPTIONS[name]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
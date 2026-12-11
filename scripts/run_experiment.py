"""Run the same backtest across several tickers and print a summary."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from stockforecast.config import DEFAULT_START, results_dir
from stockforecast.data import get_prices
from stockforecast.evaluate import compare_models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", default="SPY,AAPL,MSFT,NVDA,JPM")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--test-days", type=int, default=504)
    parser.add_argument("--initial-train", type=int, default=1000)
    parser.add_argument("--refit-every", type=int, default=21)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument(
        "--models",
        default="naive,mean,ar1,ridge,hgb,ensemble",
    )
    parser.add_argument("--out", help="CSV output path (default: results/cross_section.csv)")
    args = parser.parse_args()

    tickers = [item.strip().upper() for item in args.tickers.split(",") if item.strip()]
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    rows = []

    for ticker in tickers:
        print(f"Downloading {ticker}…", flush=True)
        df = get_prices(ticker=ticker, start=args.start)
        initial_train = min(args.initial_train, max(250, len(df) - args.test_days - 10))
        table = compare_models(
            df,
            models=models,
            ticker=ticker,
            start=args.start,
            test_days=args.test_days,
            initial_train=initial_train,
            refit_every=args.refit_every,
            cost_bps=args.cost_bps,
        )
        for _, row in table.iterrows():
            rows.append({"ticker": ticker, **row.to_dict()})
        print(f"  {len(df)} rows, {len(table)} models scored", flush=True)

    output = pd.DataFrame(rows)
    destination = Path(args.out) if args.out else results_dir() / "cross_section.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)

    pivot = output.pivot(index="ticker", columns="model", values="directional_accuracy")
    print("\nDirectional accuracy by ticker and model:")
    print(pivot.round(3).to_string())

    summary = (
        output.groupby("model")["directional_accuracy"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    print("\nAverage directional accuracy across tickers:")
    print(summary.round(3).to_string())

    print(
        "\nA few points of difference is within noise. The constant 'mean' model's "
        "accuracy is largely the share of up days in each test window."
    )
    print(f"\nSaved {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
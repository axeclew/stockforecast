# stockforecast

Daily stock return forecasts with honest walk-forward backtests.

> **Read this first.** This is an educational research project, not a trading
> system. In the SPY backtest below, every learned model is at or below
> coin-flip directional accuracy, and the long/flat strategy trails buy-and-hold.
> That is a normal result for daily returns. The project is built to make that
> result visible instead of hiding it behind a promising-sounding accuracy figure.

![CI](https://github.com/axeclew/stockforecast/actions/workflows/ci.yml/badge.svg)

## What it does

- Downloads adjusted daily OHLCV data from Yahoo Finance via `yfinance`, or
  reads a local CSV / synthetic data set.
- Builds point-in-time technical features (returns, volatility, moving averages,
  MACD, RSI, range, volume, gaps).
- Forecasts the **next-day log return** with seven baselines/models: naive price
  persistence, historical mean, AR(1), ridge regression, histogram gradient
  boosting, random forest, and a ridge + boosting ensemble.
- Evaluates every model on identical expanding-window walk-forward folds, with
  refits, realistic turnover costs, and a long/flat strategy compared with
  buy-and-hold.
- Serves forecasts and backtests from a FastAPI service and a small web dashboard.
- Includes a CLI, tests, Docker, and GitHub Actions CI.

## Quickstart

```bash
git clone https://github.com/axeclew/stockforecast.git
cd stockforecast
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run a full SPY backtest (last 750 sessions, 1,000-session initial train window):

```bash
stockforecast backtest \
  --ticker SPY \
  --start 2018-01-01 \
  --test-days 750 \
  --json results/spy_metrics.json \
  --plot results/spy_backtest.png
```

Produce a 5-day recursive forecast:

```bash
stockforecast forecast --ticker SPY --days 5 --model ensemble
```

Train and persist a model:

```bash
stockforecast train --ticker SPY --model ridge
```

Use a local CSV instead of downloading (columns: `Date,Open,High,Low,Close,Volume`):

```bash
stockforecast backtest --csv prices.csv --models ridge,hgb --test-days 250
```

List models:

```bash
stockforecast models
```

## API and dashboard

```bash
uvicorn app.api:app --reload --port 8001
```

Open <http://127.0.0.1:8001> for the dashboard. Port 8000 is conventional, but
use 8001 (or another free port) if something else already owns 8000. Example
API calls:

```bash
curl -s -X POST http://127.0.0.1:8001/api/forecast \
  -H 'Content-Type: application/json' \
  -d '{"ticker":"SPY","days":5,"model":"ensemble"}'

curl -s "http://127.0.0.1:8001/api/backtest/SPY?model=ridge&test_days=750" | jq '.metrics'
```

`POST /api/train` fits and persists a model; `POST /api/forecast` trains one
automatically if it does not exist yet. Multi-step forecasts are recursive:
each predicted return is fed back into the feature pipeline, so uncertainty
compounds. Treat them as scenarios, not guarantees.

## Docker

```bash
docker build -t stockforecast .
docker run --rm -p 8000:8000 stockforecast
```

## How the evaluation works

**Target.** For each day `t`, the target is the next-day log return:

```
y_t = ln(C_{t+1} / C_t)
```

Predicting returns, not price levels, avoids the model learning trend and makes
errors comparable across price regimes. Prices are reconstructed for reporting
as `C_t * exp(y_hat_t)`.

**Features.** All features use data available at `t`: 1/5/10/21/63-day returns,
realized volatility, distance from moving averages, MACD, RSI(14), intraday
range/body/close position, volume z-score/change, and overnight gaps. A test
recomputes every feature from a data prefix and verifies it matches the full
sample, which guards against look-ahead leakage.

**Walk-forward.** The data is split in time, never shuffled. The first 1,000
labeled rows train the initial model; the final 750 rows are the test set. The
model is refit every 21 sessions on all data available before each prediction.
Standardization is fitted inside each training fold. The test set is therefore
strictly out of sample.

**Strategy.** The model is long when the predicted return is positive and flat
otherwise. It pays a configurable cost (default 5 bps) per unit of position
change. There is no shorting, slippage model beyond the cost, or execution
friction assumption beyond trading at the close.

**Metrics.** Return RMSE/MAE in log returns and basis points; directional
accuracy (share of days where the predicted sign matches the actual sign); the
up-day rate in the test window, which is the accuracy of an always-long model;
the difference between those two (`directional_edge_vs_always_long`); price
RMSE/MAE; strategy and buy-and-hold CAGR, volatility, Sharpe, max drawdown;
trade count; and average exposure. Naive predictions have no meaningful sign,
so their directional accuracy is reported as null.

## Results: SPY, 2018-01-01 to present

Test window: the final 750 sessions; initial train: 1,000 sessions; refit every
21 sessions; 5 bps per trade. The test period ended 2026-12-09.

| model | direction | vs always-long | RMSE (bp) | MAE (bp) | strategy CAGR | buy & hold CAGR | trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive (price unchanged) | — | — | 100.5 | 67.3 | 0.00% | 17.58% | 0 |
| mean (historical mean) | 55.9% | 0.0 pts | 100.3 | 66.8 | 17.56% | 17.58% | 1 |
| AR(1) | 51.6% | −4.3 pts | **100.1** | 67.3 | 5.56% | 17.58% | 325 |
| ridge | 49.6% | −6.3 pts | 102.3 | 69.7 | 0.92% | 17.58% | 245 |
| ensemble | 49.5% | −6.4 pts | 102.4 | 68.9 | −0.82% | 17.58% | 207 |
| HGB | 48.8% | −7.1 pts | 104.7 | 70.0 | 3.91% | 17.58% | 160 |
| random forest | 48.5% | −7.3 pts | 101.9 | 70.3 | 6.86% | 17.58% | 266 |

![SPY backtest](results/spy_backtest.png)

What this says:

- The test window was up 55.9% of days. The `mean` model is effectively
  always-long, so its 55.9% is the market's up-day rate, not forecast skill;
  its edge over always-long is exactly zero.
- AR(1) has the lowest return RMSE (100.1 bp), marginally better than
  persistence, but its directional edge is negative. Lower error on returns is
  not the same as a usable signal.
- The supervised models mostly have higher return RMSE than naive persistence,
  meaning their predictions add variance rather than remove it. Their strategies
  trade often and trail buy-and-hold on CAGR and Sharpe.
- This is one 750-session window, i.e. one broad market regime. The
  cross-ticker check below is a sanity check, not a significance test.

### Cross-ticker check

Same setup with 504-session test windows, 1,000-session initial training,
21-session refits, and 5 bps costs:

| ticker | naive | mean | AR(1) | ridge | HGB | ensemble |
|---|---:|---:|---:|---:|---:|---:|
| AAPL | — | 52.6% | 47.8% | 48.8% | 49.0% | 49.2% |
| JPM | — | 55.2% | 54.0% | 51.8% | 49.6% | 53.4% |
| MSFT | — | 51.2% | 51.4% | 51.6% | 48.8% | 47.8% |
| NVDA | — | 50.4% | 51.0% | 49.6% | 51.6% | 52.0% |
| SPY | — | 53.4% | 50.8% | 48.0% | 50.6% | 47.8% |

Averaged across tickers: mean 52.5%, AR(1) 51.0%, ensemble 50.0%, ridge
50.0%, and HGB 49.9%. Naive is omitted because a zero return has no sign to
score; its RMSE is the persistence baseline.

The `mean` model is effectively always-long, so its number is mostly each
window's up-day rate, not forecast skill. Learned models range from 47.8% to
54.0%, with no consistent edge; a few points is within noise. Full metrics are
in `results/cross_section.csv`.

Reproduce the matrix with:

```bash
python scripts/run_experiment.py \
  --tickers SPY,AAPL,MSFT,NVDA,JPM \
  --test-days 504 \
  --out results/cross_section.csv
```

## Project layout

```text
stockforecast/
├── src/stockforecast/
│   ├── cli.py          # argparse CLI: data, backtest, forecast, train, models
│   ├── config.py       # paths and default parameters
│   ├── data.py         # Yahoo Finance download, CSV loading, validation, synthetic data
│   ├── features.py     # point-in-time feature engineering
│   ├── models.py       # baselines and supervised models
│   ├── evaluate.py     # walk-forward splits, metrics, strategy simulation
│   ├── forecast.py     # recursive forecasting and model persistence
│   ├── report.py       # backtest figures
│   └── __main__.py     # python -m stockforecast
├── app/api.py          # FastAPI service and dashboard
├── tests/              # pytest suite (synthetic data, no network)
├── scripts/run_experiment.py
├── results/            # generated SPY metrics, plot, cross-section
├── pyproject.toml
├── Dockerfile
└── .github/workflows/ci.yml
```

## Adding a ticker or your own data

Any ticker with sufficient history works:

```bash
stockforecast backtest --ticker AAPL --start 2018-01-01 --test-days 504
stockforecast forecast --ticker MSFT --days 10 --model hgb
```

For private data, use a CSV with the same OHLCV columns and pass `--csv`. The
loader validates positive prices, high/low consistency, duplicate dates, and
missing values. For code-level use:

```python
from stockforecast.data import synthetic_prices
from stockforecast.evaluate import compare_models

df = synthetic_prices(n=1200, seed=3)
print(compare_models(df, models=["ridge", "hgb", "ensemble"],
                    test_days=250, initial_train=750, refit_every=21))
```

## Tests and CI

```bash
pytest -q
ruff check .
```

The suite covers data cleaning/round-trips, point-in-time feature invariants,
target construction, every model's fit/predict behavior, walk-forward folds and
metrics, CLI workflows with local CSVs, and the FastAPI endpoints. Tests use
synthetic data and do not touch the network. GitHub Actions runs pytest and
ruff on Python 3.11 and 3.12.

## Limitations and disclosure

- Daily stock returns are noisy and largely unpredictable from price history
  alone. This project uses only technical price/volume features; it does not use
  fundamentals, news, sentiment, macro data, or transaction-level data.
- Models are deliberately simple and lightly tuned. Results are sensitive to the
  test window, feature set, and tuning choices.
- Recursive multi-step forecasts compound model error and assume the feature
  distribution stays stable.
- Yahoo Finance data can be revised, adjusted, or delayed. The backtest assumes
  close-to-close execution and simplified costs.
- Past performance does not guarantee future results. Nothing here is financial,
  investment, or legal advice. Use at your own risk.

## License

MIT. See [LICENSE](LICENSE).

Main contributor: [Rishi K](https://github.com/axeclew).
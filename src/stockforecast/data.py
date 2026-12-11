"""Price data acquisition and validation.

Yahoo Finance is used for daily OHLCV data via ``yfinance``. Local CSV
files and synthetic data are supported so the pipeline can be run and
tested without network access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class DataError(RuntimeError):
    """Raised when price data is missing, malformed, or unavailable."""


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an OHLCV DataFrame.

    Handles yfinance's MultiIndex columns, a ``Date`` column, timezone-aware
    indexes, duplicate dates, and non-numeric values. Rows with unusable
    prices are dropped; an error is raised if nothing valid remains.
    """

    if df is None or df.empty:
        raise DataError("Price data is empty.")

    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance returns (field, ticker) columns for some downloads.
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(column).strip() for column in df.columns]
    df = df.rename(columns={"Adj Close": "Close", "Vol": "Volume"})

    if "Unnamed: 0" in df.columns and df.columns[0] == "Unnamed: 0":
        df = df.rename(columns={"Unnamed: 0": "Date"})

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce")
        df = df.set_index("Date")

    index = pd.to_datetime(df.index, utc=True, errors="coerce")
    if isinstance(index, pd.DatetimeIndex) and index.tz is not None:
        index = index.tz_localize(None)
    df.index = index
    df = df[df.index.notna()]

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): {', '.join(missing)}")

    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)

    valid = (
        (df["High"] >= df["Low"])
        & (df["High"] > 0)
        & (df["Low"] > 0)
        & (df["Close"] > 0)
    )
    df = df[valid]
    if df.empty:
        raise DataError("No valid OHLCV rows remain after cleaning.")

    return df[REQUIRED_COLUMNS].astype(float)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate OHLCV data from a CSV file."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise DataError(f"CSV not found: {csv_path}")
    try:
        raw = pd.read_csv(csv_path)
    except Exception as exc:  # pragma: no cover - pandas raises several types
        raise DataError(f"Could not read CSV {csv_path}: {exc}") from exc
    return _clean_ohlcv(raw)


def fetch_prices(
    ticker: str,
    start: str = "2018-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Download daily adjusted OHLCV data for ``ticker``."""

    symbol = (ticker or "").strip().upper()
    if not symbol:
        raise DataError("Ticker must be a non-empty string.")

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise DataError("yfinance is not installed. Run: pip install yfinance") from exc

    try:
        raw = yf.download(
            symbol,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except Exception as exc:
        raise DataError(f"Could not download {symbol} from Yahoo Finance: {exc}") from exc

    df = _clean_ohlcv(raw)
    if len(df) < 30:
        raise DataError(
            f"{symbol} returned only {len(df)} valid rows. Try an earlier --start date."
        )
    return df


def get_prices(
    *,
    ticker: str | None = None,
    csv: str | Path | None = None,
    start: str = "2018-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Load prices from a CSV path or download them for a ticker."""

    if csv:
        return load_csv(csv)
    if not ticker:
        raise DataError("Provide either ticker or csv.")
    return fetch_prices(ticker, start=start, end=end)


def synthetic_prices(
    n: int = 1000,
    start: str = "2018-01-01",
    seed: int = 7,
    initial_price: float = 100.0,
    mu: float = 0.0002,
    sigma: float = 0.015,
) -> pd.DataFrame:
    """Generate a deterministic, realistic-looking OHLCV data set.

    Intended for tests, demos, and offline use. It is not historical data.
    """

    if n < 30:
        raise ValueError("n must be at least 30.")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    returns = rng.normal(mu, sigma, n)
    close = initial_price * np.exp(np.cumsum(returns))
    previous_close = np.r_[initial_price, close[:-1]]
    open_price = previous_close * np.exp(rng.normal(0, 0.004, n))
    spread = np.abs(rng.normal(0, 0.008, n))
    high = np.maximum(open_price, close) * (1 + 0.5 * spread)
    low = np.minimum(open_price, close) * (1 - 0.5 * spread)
    volume = rng.lognormal(10.0, 0.4, n)

    df = pd.DataFrame(
        {
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df.astype(float)
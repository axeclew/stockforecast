"""Feature engineering.

Every feature at time ``t`` uses only information available at ``t``. The
target is the next day's log return, so no future price is ever used as a
feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "return_1",
    "return_5",
    "return_10",
    "return_21",
    "return_63",
    "vol_5",
    "vol_21",
    "vol_63",
    "sma_5",
    "sma_21",
    "sma_63",
    "macd",
    "macd_signal",
    "macd_hist",
    "rsi_14",
    "range_pct",
    "body_pct",
    "close_position",
    "volume_z_20",
    "volume_change_5",
    "gap",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build lagged, point-in-time features aligned to ``df.index``."""

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    close = df["Close"].astype(float)
    log_close = np.log(close)
    ret = log_close.diff()

    out = pd.DataFrame(index=df.index)
    out["return_1"] = ret
    out["return_5"] = ret.rolling(5).sum()
    out["return_10"] = ret.rolling(10).sum()
    out["return_21"] = ret.rolling(21).sum()
    out["return_63"] = ret.rolling(63).sum()

    out["vol_5"] = ret.rolling(5).std()
    out["vol_21"] = ret.rolling(21).std()
    out["vol_63"] = ret.rolling(63).std()

    out["sma_5"] = close / close.rolling(5).mean() - 1
    out["sma_21"] = close / close.rolling(21).mean() - 1
    out["sma_63"] = close / close.rolling(63).mean() - 1

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = (ema_12 - ema_26) / close
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    out["macd"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_line - macd_signal

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    out["range_pct"] = (df["High"] - df["Low"]) / close
    out["body_pct"] = (close - df["Open"]) / close
    out["close_position"] = (close - df["Low"]) / (df["High"] - df["Low"]).replace(0.0, np.nan)

    volume = df["Volume"].astype(float)
    volume_std = volume.rolling(20).std().replace(0.0, np.nan)
    out["volume_z_20"] = (volume - volume.rolling(20).mean()) / volume_std
    out["volume_change_5"] = volume / volume.shift(5) - 1

    out["gap"] = np.log(df["Open"] / close.shift(1))

    out = out.replace([np.inf, -np.inf], np.nan)
    if list(out.columns) != FEATURE_NAMES:
        raise RuntimeError("Feature columns have drifted; update FEATURE_NAMES.")
    return out.astype(float)


def build_dataset(df: pd.DataFrame, target_column: str = "target") -> pd.DataFrame:
    """Return features plus the next-day log return, with warm-up removed."""

    features = build_features(df)
    close = df["Close"].astype(float)
    target = np.log(close).shift(-1) - np.log(close)
    data = features.copy()
    data[target_column] = target
    return data.dropna()
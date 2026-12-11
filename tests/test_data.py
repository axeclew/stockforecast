from __future__ import annotations

import pandas as pd
import pytest

from stockforecast.data import DataError, get_prices, load_csv, synthetic_prices


def test_synthetic_prices_are_valid(prices):
    assert list(prices.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert prices.index.is_monotonic_increasing
    assert not prices.index.has_duplicates
    assert (prices["High"] >= prices["Low"]).all()
    assert (prices["Close"] > 0).all()


def test_csv_roundtrip(tmp_path, prices):
    path = tmp_path / "prices.csv"
    prices.to_csv(path)
    loaded = load_csv(path)
    pd.testing.assert_frame_equal(loaded, prices, check_freq=False)


def test_load_csv_missing_required_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(
        "Date,Open,High,Low,Close\n2020-01-02,100,101,99,100.5\n"
    )
    with pytest.raises(DataError, match="Volume"):
        load_csv(path)


def test_clean_drops_invalid_rows(tmp_path, prices):
    broken = prices.copy()
    broken.iloc[10, broken.columns.get_loc("Close")] = 0
    broken.iloc[11, broken.columns.get_loc("High")] = 0
    path = tmp_path / "broken.csv"
    broken.to_csv(path)

    loaded = load_csv(path)
    assert prices.index[10] not in loaded.index
    assert prices.index[11] not in loaded.index
    assert not loaded.isna().any().any()


def test_get_prices_requires_a_source():
    with pytest.raises(DataError, match="Provide either"):
        get_prices()


def test_synthetic_prices_require_enough_rows():
    with pytest.raises(ValueError, match="at least 30"):
        synthetic_prices(n=20)
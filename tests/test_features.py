from __future__ import annotations

import numpy as np
import pytest

from stockforecast.features import FEATURE_NAMES, build_dataset, build_features


def test_feature_columns_are_stable(prices):
    full = build_features(prices)
    shorter = build_features(prices.iloc[:-100])
    assert list(full.columns) == FEATURE_NAMES
    assert list(shorter.columns) == FEATURE_NAMES
    assert len(full) == len(prices)


def test_features_are_point_in_time(prices):
    full = build_features(prices)
    for position in [100, 300, len(prices) - 1]:
        prefix = build_features(prices.iloc[: position + 1])
        np.testing.assert_allclose(
            full.iloc[position].to_numpy(dtype=float),
            prefix.iloc[position].to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-15,
            equal_nan=True,
        )


def test_dataset_target_is_next_day_return(prices):
    data = build_dataset(prices)
    assert "target" in data.columns
    assert not data.isna().any().any()

    date = data.index[50]
    position = prices.index.get_loc(date)
    expected = np.log(prices["Close"].iloc[position + 1] / prices["Close"].iloc[position])
    assert data.loc[date, "target"] == pytest.approx(expected)


def test_dataset_removes_warmup_and_final_row(prices):
    data = build_dataset(prices)
    assert data.index[0] > prices.index[0]
    assert data.index[-1] < prices.index[-1]
    assert len(data) < len(prices)
from __future__ import annotations

import pytest

from stockforecast.data import synthetic_prices
from stockforecast.features import build_dataset


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("STOCKFORECAST_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("STOCKFORECAST_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("STOCKFORECAST_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def prices():
    return synthetic_prices(n=600, start="2020-01-01", seed=42)


@pytest.fixture
def dataset(prices):
    return build_dataset(prices)
from __future__ import annotations

from fastapi.testclient import TestClient

import app.api as api


def test_dashboard_is_served():
    with TestClient(api.app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "stockforecast" in response.text


def test_forecast_endpoint_trains_on_synthetic_data(monkeypatch, tmp_path, prices):
    monkeypatch.setattr("stockforecast.forecast.get_prices", lambda **kwargs: prices)
    monkeypatch.setenv("STOCKFORECAST_MODELS_DIR", str(tmp_path / "models"))

    with TestClient(api.app) as client:
        response = client.post(
            "/api/forecast",
            json={"ticker": "TEST", "days": 3, "model": "ridge"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["trained"] is True
    assert len(payload["forecast"]) == 3
    assert all(row["predicted_close"] > 0 for row in payload["forecast"])


def test_backtest_endpoint_returns_metrics(monkeypatch, prices):
    monkeypatch.setattr(api, "get_prices", lambda **kwargs: prices)

    with TestClient(api.app) as client:
        response = client.get(
            "/api/backtest/TEST?model=ridge&test_days=120&initial_train=200&refit_every=20"
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["metrics"]["n_observations"] == 120
    assert "strategy_cagr" in payload["metrics"]


def test_compare_endpoint_runs_identical_folds(monkeypatch, prices):
    monkeypatch.setattr(api, "get_prices", lambda **kwargs: prices)

    with TestClient(api.app) as client:
        response = client.get(
            "/api/compare/TEST?test_days=120&initial_train=200&refit_every=20"
            "&models=naive,ridge,hgb"
        )

    assert response.status_code == 200
    payload = response.json()
    assert [row["model"] for row in payload["models"]] == ["naive", "ridge", "hgb"]
    assert all("rmse_bp" in row for row in payload["models"])
    assert payload["models"][0]["directional_accuracy"] is None
from __future__ import annotations

import json

import pandas as pd

from stockforecast.cli import main


def _write_prices(tmp_path, prices):
    path = tmp_path / "prices.csv"
    prices.to_csv(path)
    return path


def test_backtest_cli_with_local_csv(tmp_path, prices):
    csv_path = _write_prices(tmp_path, prices)
    json_path = tmp_path / "metrics.json"
    plot_path = tmp_path / "plot.png"

    exit_code = main(
        [
            "backtest",
            "--csv",
            str(csv_path),
            "--ticker",
            "TEST",
            "--test-days",
            "120",
            "--initial-train",
            "200",
            "--refit-every",
            "20",
            "--models",
            "naive,ridge",
            "--json",
            str(json_path),
            "--plot",
            str(plot_path),
        ]
    )

    assert exit_code == 0
    payload = json.loads(json_path.read_text())
    assert set(payload["results"]) == {"naive", "ridge"}
    assert all("directional_accuracy" in item for item in payload["results"].values())
    assert plot_path.exists()
    assert plot_path.stat().st_size > 0


def test_forecast_cli_with_local_csv(tmp_path, prices):
    csv_path = _write_prices(tmp_path, prices)
    output = tmp_path / "forecast.csv"

    exit_code = main(
        [
            "forecast",
            "--csv",
            str(csv_path),
            "--ticker",
            "TEST",
            "--days",
            "3",
            "--model",
            "naive",
            "--out",
            str(output),
        ]
    )

    assert exit_code == 0
    forecast = pd.read_csv(output)
    assert len(forecast) == 3
    assert (forecast["predicted_close"] > 0).all()


def test_models_command_lists_all_models():
    assert main(["models"]) == 0


def test_backtest_cli_folds_write_fold_analysis(tmp_path, prices):
    csv_path = _write_prices(tmp_path, prices)
    json_path = tmp_path / "folds.json"

    exit_code = main(
        [
            "backtest",
            "--csv",
            str(csv_path),
            "--ticker",
            "TEST",
            "--test-days",
            "120",
            "--initial-train",
            "200",
            "--refit-every",
            "20",
            "--models",
            "ridge",
            "--folds",
            "4",
            "--json",
            str(json_path),
        ]
    )

    assert exit_code == 0
    payload = json.loads(json_path.read_text())
    assert payload["parameters"]["folds"] == 4
    assert len(payload["fold_analysis"]["ridge"]["folds"]) == 4
    assert payload["fold_analysis"]["ridge"]["summary"]["n_folds"] == 4
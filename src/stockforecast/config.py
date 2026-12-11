"""Paths and defaults for stockforecast."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_TICKER = "SPY"
DEFAULT_START = "2018-01-01"
DEFAULT_TEST_DAYS = 750
DEFAULT_INITIAL_TRAIN = 1000
DEFAULT_REFIT_EVERY = 21
DEFAULT_COST_BPS = 5.0
DEFAULT_MODEL = "ensemble"
TRADING_DAYS = 252


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.expanduser().resolve()


def data_dir() -> Path:
    return _env_path("STOCKFORECAST_DATA_DIR", PROJECT_ROOT / "data")


def models_dir() -> Path:
    return _env_path("STOCKFORECAST_MODELS_DIR", PROJECT_ROOT / "models")


def results_dir() -> Path:
    return _env_path("STOCKFORECAST_RESULTS_DIR", PROJECT_ROOT / "results")


def ensure_dirs() -> None:
    for directory in (data_dir(), models_dir(), results_dir()):
        directory.mkdir(parents=True, exist_ok=True)
"""FastAPI service and dashboard for stockforecast."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from stockforecast.config import (
    DEFAULT_COST_BPS,
    DEFAULT_INITIAL_TRAIN,
    DEFAULT_MODEL,
    DEFAULT_START,
    DEFAULT_TEST_DAYS,
    ensure_dirs,
)
from stockforecast.data import DataError, get_prices
from stockforecast.evaluate import walk_forward
from stockforecast.forecast import fit_and_save_model, run_forecast
from stockforecast.models import MODEL_NAMES, get_model
from stockforecast.report import backtest_png

ensure_dirs()

app = FastAPI(
    title="stockforecast API",
    version="0.1.0",
    description="Walk-forward stock return forecasts and backtests.",
)


class TrainRequest(BaseModel):
    ticker: str = "SPY"
    model: str = DEFAULT_MODEL
    start: str = DEFAULT_START


class ForecastRequest(BaseModel):
    ticker: str = "SPY"
    days: int = Field(default=5, ge=1, le=252)
    model: str = DEFAULT_MODEL
    start: str | None = None
    refit: bool = False


class BacktestParams(BaseModel):
    model: str = DEFAULT_MODEL
    start: str = DEFAULT_START
    test_days: int = Field(default=DEFAULT_TEST_DAYS, ge=10, le=3000)
    initial_train: int = Field(default=DEFAULT_INITIAL_TRAIN, ge=50)
    refit_every: int = Field(default=21, ge=1)
    cost_bps: float = Field(default=DEFAULT_COST_BPS, ge=0, le=100)


def _error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.1.0",
        "models": list(MODEL_NAMES),
    }


@app.post("/api/train")
def train(req: TrainRequest) -> dict[str, Any]:
    try:
        data = get_prices(ticker=req.ticker, start=req.start)
        _model, meta, path = fit_and_save_model(
            data, req.ticker, req.model, start=req.start
        )
    except (DataError, ValueError) as exc:
        raise _error(exc) from exc
    return {
        "ticker": req.ticker.upper(),
        "model": req.model,
        "n_rows": meta["n_rows"],
        "last_date": meta["last_date"],
        "trained_at": meta["trained_at"],
        "path": str(path),
    }


@app.post("/api/forecast")
def forecast(req: ForecastRequest) -> dict[str, Any]:
    try:
        data, _model, meta, forecasts, trained = run_forecast(
            ticker=req.ticker,
            horizon=req.days,
            model_name=req.model,
            start=req.start,
            refit=req.refit,
        )
    except (DataError, ValueError) as exc:
        raise _error(exc) from exc

    records = forecasts.copy()
    records["date"] = pd.to_datetime(records["date"]).dt.strftime("%Y-%m-%d")
    return {
        "ticker": req.ticker.upper(),
        "model": req.model,
        "trained": trained,
        "as_of": data.index[-1].date().isoformat(),
        "last_close": float(data["Close"].iloc[-1]),
        "model_trained_rows": meta["n_rows"],
        "forecast": records.to_dict("records"),
    }


@app.get("/api/backtest/{ticker}")
def backtest(
    ticker: str,
    model: str = DEFAULT_MODEL,
    start: str = DEFAULT_START,
    test_days: int = Query(default=DEFAULT_TEST_DAYS, ge=10, le=3000),
    initial_train: int = Query(default=DEFAULT_INITIAL_TRAIN, ge=50),
    refit_every: int = Query(default=21, ge=1),
    cost_bps: float = Query(default=DEFAULT_COST_BPS, ge=0, le=100),
) -> dict[str, Any]:
    params = BacktestParams(
        model=model,
        start=start,
        test_days=test_days,
        initial_train=initial_train,
        refit_every=refit_every,
        cost_bps=cost_bps,
    )
    try:
        data = get_prices(ticker=ticker, start=params.start)
        result = walk_forward(
            data,
            params.model,
            ticker=ticker,
            start=params.start,
            test_days=params.test_days,
            initial_train=params.initial_train,
            refit_every=params.refit_every,
            cost_bps=params.cost_bps,
        )
    except (DataError, ValueError) as exc:
        raise _error(exc) from exc
    return {
        "ticker": ticker.upper(),
        "model": params.model,
        "parameters": params.model_dump(),
        "metrics": result.metrics,
    }


@app.get("/api/compare/{ticker}")
def model_comparison(
    ticker: str,
    start: str = DEFAULT_START,
    test_days: int = Query(default=DEFAULT_TEST_DAYS, ge=10, le=3000),
    initial_train: int = Query(default=DEFAULT_INITIAL_TRAIN, ge=50),
    refit_every: int = Query(default=21, ge=1),
    cost_bps: float = Query(default=DEFAULT_COST_BPS, ge=0, le=100),
    models: str = "naive,mean,ar1,ridge,hgb,ensemble",
) -> dict[str, Any]:
    """Backtest several models on identical folds for one ticker."""

    names = [item.strip() for item in models.split(",") if item.strip()]
    if not names:
        raise HTTPException(status_code=400, detail="At least one model is required.")
    for name in names:
        try:
            get_model(name)
        except ValueError as exc:
            raise _error(exc) from exc

    try:
        data = get_prices(ticker=ticker, start=start)
        results = [
            walk_forward(
                data,
                name,
                ticker=ticker,
                start=start,
                test_days=test_days,
                initial_train=initial_train,
                refit_every=refit_every,
                cost_bps=cost_bps,
            )
            for name in names
        ]
    except (DataError, ValueError) as exc:
        raise _error(exc) from exc

    return {
        "ticker": ticker.upper(),
        "parameters": {
            "start": start,
            "test_days": test_days,
            "initial_train": initial_train,
            "refit_every": refit_every,
            "cost_bps": cost_bps,
            "models": names,
        },
        "models": [{"model": result.model, **result.metrics} for result in results],
    }


_CHART_CACHE: dict[tuple, tuple[float, bytes]] = {}


@app.get("/api/chart/{ticker}")
def chart(
    ticker: str,
    model: str = DEFAULT_MODEL,
    start: str = DEFAULT_START,
    test_days: int = Query(default=DEFAULT_TEST_DAYS, ge=10, le=3000),
    initial_train: int = Query(default=DEFAULT_INITIAL_TRAIN, ge=50),
    refit_every: int = Query(default=21, ge=1),
    cost_bps: float = Query(default=DEFAULT_COST_BPS, ge=0, le=100),
) -> Response:
    key = (ticker.upper(), model, start, test_days, initial_train, refit_every, cost_bps)
    now = time.time()
    cached = _CHART_CACHE.get(key)
    if cached and now - cached[0] < 300:
        return Response(content=cached[1], media_type="image/png")

    try:
        data = get_prices(ticker=ticker, start=start)
        result = walk_forward(
            data,
            model,
            ticker=ticker,
            start=start,
            test_days=test_days,
            initial_train=initial_train,
            refit_every=refit_every,
            cost_bps=cost_bps,
        )
        image = backtest_png(result)
    except (DataError, ValueError) as exc:
        raise _error(exc) from exc

    _CHART_CACHE[key] = (now, image)
    while len(_CHART_CACHE) > 8:
        _CHART_CACHE.pop(next(iter(_CHART_CACHE)))
    return Response(content=image, media_type="image/png")


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>stockforecast</title>
<style>
  :root {
    --bg: #0b1220;
    --card: #111c31;
    --border: #24334f;
    --text: #e8eefc;
    --muted: #93a4c0;
    --accent: #4cc2ff;
    --good: #45d6a4;
    --bad: #ff7b8a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: radial-gradient(circle at 20% 0%, #162642 0, var(--bg) 45%);
    color: var(--text);
    font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  main { max-width: 1120px; margin: 0 auto; padding: 40px 22px 56px; }
  header { margin-bottom: 26px; }
  .brand { font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }
  .brand .mark {
    display: inline-block; width: 11px; height: 11px; margin-right: 10px;
    border-radius: 50%; background: var(--accent); box-shadow: 0 0 18px var(--accent);
  }
  .tagline { color: var(--muted); margin: 6px 0 0; }
  .card {
    background: linear-gradient(180deg, rgba(255,255,255,0.025), rgba(255,255,255,0)), var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 18px;
    box-shadow: 0 18px 40px rgba(0,0,0,0.22);
  }
  h2 { margin: 0 0 12px; font-size: 16px; letter-spacing: 0.01em; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  input, select, button {
    font: inherit;
    color: var(--text);
    background: #0c1628;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    outline: none;
  }
  input:focus, select:focus { border-color: var(--accent); }
  input#ticker { width: 130px; text-transform: uppercase; }
  input#days { width: 90px; }
  button {
    background: var(--accent);
    color: #04101f;
    font-weight: 700;
    border-color: transparent;
    cursor: pointer;
  }
  button:hover { filter: brightness(1.06); }
  button:disabled { opacity: 0.6; cursor: progress; }
  .status { color: var(--muted); font-size: 14px; }
  .status.error { color: var(--bad); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .muted { color: var(--muted); font-size: 14px; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: right; padding: 9px 8px; border-bottom: 1px solid rgba(255,255,255,0.07); white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  thead th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }
  tbody tr:last-child td { border-bottom: 0; }
  .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 18px; font-size: 14px; }
  .metrics div { display: flex; justify-content: space-between; gap: 12px; border-bottom: 1px dashed rgba(255,255,255,0.08); padding: 6px 0; }
  .metrics span { color: var(--muted); }
  .metrics strong { font-weight: 600; }
  .chart-wrap { margin-top: 16px; }
  .chart-wrap img { width: 100%; height: auto; border-radius: 12px; border: 1px solid var(--border); background: #0c1628; }
  .note { color: var(--muted); font-size: 13px; margin: 14px 0 0; }
  footer { color: var(--muted); font-size: 13px; margin-top: 28px; }
  .pos { color: var(--good); }
  .neg { color: var(--bad); }
</style>
</head>
<body>
<main>
  <header>
    <div class="brand"><span class="mark"></span>stockforecast</div>
    <p class="tagline">Daily return forecasts with a walk-forward backtest and a long/flat strategy.</p>
  </header>

  <section class="card controls">
    <input id="ticker" value="SPY" aria-label="Ticker">
    <select id="model" aria-label="Model">
      <option value="naive">naive — persistent price</option>
      <option value="mean">mean — historical mean</option>
      <option value="ar1">ar1 — AR(1)</option>
      <option value="ridge">ridge — linear</option>
      <option value="hgb">hgb — gradient boosting</option>
      <option value="rf">rf — random forest</option>
      <option value="ensemble" selected>ensemble — ridge + boosting</option>
    </select>
    <input id="days" type="number" min="1" max="252" value="5" aria-label="Forecast days">
    <button id="run">Run forecast</button>
    <span id="status" class="status">Loading…</span>
  </section>

  <div class="grid">
    <section class="card">
      <h2>Latest forecast</h2>
      <p id="forecast-meta" class="muted">Loading…</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Date</th><th>Predicted return</th><th>Predicted close</th></tr></thead>
          <tbody id="forecast-body"><tr><td colspan="3" class="muted">Loading…</td></tr></tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Backtest</h2>
      <div id="metrics" class="metrics">Loading…</div>
      <div class="chart-wrap"><img id="chart" alt="Backtest equity curve and prediction scatter"></div>
      <p class="note">Direction accuracy near 0.50 means no usable signal. The strategy is long/flat and pays costs on position changes; this is not financial advice.</p>
    </section>
  </div>

  <section class="card">
    <h2>Model comparison</h2>
    <p class="muted">Same 750-session test window for every model. Edge is directional accuracy minus the up-day rate; positive means the model beat always-long.</p>
    <button id="compare">Compare all models</button>
    <span id="compare-status" class="status">Not run yet.</span>
    <div class="table-wrap" style="margin-top:14px">
      <table>
        <thead><tr><th>Model</th><th>Direction</th><th>Edge</th><th>RMSE (bp)</th><th>Strat CAGR</th><th>BH CAGR</th><th>Sharpe</th></tr></thead>
        <tbody id="compare-body"><tr><td colspan="7" class="muted">Click compare to run all models.</td></tr></tbody>
      </table>
    </div>
    <p class="note">Naive has no directional score because a zero return has no sign. The dashboard compares six models; random forest is available via the API.</p>
  </section>

  <footer>
    Data: Yahoo Finance via yfinance. Models are fitted on daily log returns and evaluated out of sample.
    Past performance does not guarantee future results.
  </footer>
</main>
<script>
  const state = { ticker: "SPY", model: "ensemble", days: 5 };
  const statusEl = document.getElementById("status");

  function setStatus(message, isError = false) {
    statusEl.textContent = message;
    statusEl.classList.toggle("error", isError);
  }

  function formatSigned(value, digits = 3, suffix = "%") {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
    return `${Number(value).toFixed(digits)}${suffix}`;
  }

  async function runForecast() {
    state.ticker = document.getElementById("ticker").value.trim().toUpperCase();
    state.model = document.getElementById("model").value;
    state.days = Number(document.getElementById("days").value);
    const button = document.getElementById("run");
    button.disabled = true;
    setStatus("Fetching data and training/loading the model…");
    try {
      const response = await fetch("/api/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ticker: state.ticker,
          days: state.days,
          model: state.model,
          refit: false
        })
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      renderForecast(payload);
      setStatus(`Forecast updated${payload.trained ? " (model trained)" : ""}.`);
      loadBacktest();
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      button.disabled = false;
    }
  }

  function renderForecast(payload) {
    document.getElementById("forecast-meta").textContent =
      `${payload.ticker} · ${payload.model} · as of ${payload.as_of} · ` +
      `last close $${payload.last_close.toFixed(2)} · ` +
      `trained on ${payload.model_trained_rows.toLocaleString()} rows` +
      (payload.trained ? " · newly trained" : "");

    const body = document.getElementById("forecast-body");
    if (!payload.forecast.length) {
      body.innerHTML = '<tr><td colspan="3" class="muted">No forecast returned.</td></tr>';
      return;
    }
    body.innerHTML = payload.forecast.map((row) => {
      const change = Number(row.predicted_simple_return) * 100;
      const cls = change >= 0 ? "pos" : "neg";
      return `<tr><td>${row.date}</td>` +
        `<td><span class="${cls}">${formatSigned(change, 3)}</span></td>` +
        `<td>$${Number(row.predicted_close).toFixed(2)}</td></tr>`;
    }).join("");
  }

  async function loadBacktest() {
    const query = new URLSearchParams({
      model: state.model,
      test_days: "750"
    });
    setStatus(`Running backtest for ${state.ticker}…`);
    try {
      const response = await fetch(`/api/backtest/${encodeURIComponent(state.ticker)}?${query}`);
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      renderMetrics(payload.metrics);
      document.getElementById("chart").src =
        `/api/chart/${encodeURIComponent(state.ticker)}?model=${encodeURIComponent(state.model)}` +
        `&test_days=750&t=${Date.now()}`;
      setStatus(`Updated ${state.ticker} with ${state.model}.`);
    } catch (error) {
      setStatus(error.message, true);
    }
  }

  function renderMetrics(m) {
    const rows = [
      ["Direction accuracy", formatSigned(m.directional_accuracy, 3, "")],
      ["Return RMSE (bp)", formatSigned(m.rmse_bp, 1, "")],
      ["Strategy CAGR", formatSigned(m.strategy_cagr * 100, 2, "%")],
      ["Buy & hold CAGR", formatSigned(m.buy_hold_cagr * 100, 2, "%")],
      ["Strategy Sharpe", formatSigned(m.strategy_sharpe, 2, "")],
      ["Buy & hold Sharpe", formatSigned(m.buy_hold_sharpe, 2, "")],
      ["Strategy max drawdown", formatSigned(m.strategy_max_drawdown * 100, 2, "%")],
      ["Trades", String(m.trades)],
      ["Exposure", formatSigned(m.exposure * 100, 0, "%")],
      ["Observations", String(m.n_observations)]
    ];
    document.getElementById("metrics").innerHTML = rows
      .map(([label, value]) => `<div><span>${label}</span><strong>${value}</strong></div>`)
      .join("");
  }

  async function loadCompare() {
    const button = document.getElementById("compare");
    button.disabled = true;
    setStatus(`Comparing models for ${state.ticker}…`);
    try {
      const response = await fetch(
        `/api/compare/${encodeURIComponent(state.ticker)}?test_days=750&initial_train=1000`
      );
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      renderCompare(payload.models);
      setStatus(`Compared ${payload.models.length} models for ${state.ticker}.`);
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      button.disabled = false;
    }
  }

  function renderCompare(rows) {
    const sorted = rows.slice().sort((a, b) => {
      const ae = a.directional_edge_vs_always_long;
      const be = b.directional_edge_vs_always_long;
      if (ae === null || ae === undefined) return 1;
      if (be === null || be === undefined) return -1;
      return be - ae;
    });
    document.getElementById("compare-body").innerHTML = sorted.map((m) => {
      const direction = m.directional_accuracy === null
        ? "—"
        : Number(m.directional_accuracy).toFixed(3);
      const edge = m.directional_edge_vs_always_long;
      const edgeText = edge === null || edge === undefined
        ? "—"
        : `${edge >= 0 ? "+" : ""}${(edge * 100).toFixed(1)} pts`;
      const edgeClass = edge === null || edge === undefined ? "" : edge >= 0 ? "pos" : "neg";
      return `<tr><td>${m.model}</td><td>${direction}</td><td><span class="${edgeClass}">${edgeText}</span></td><td>${Number(m.rmse_bp).toFixed(1)}</td><td>${(m.strategy_cagr * 100).toFixed(2)}%</td><td>${(m.buy_hold_cagr * 100).toFixed(2)}%</td><td>${Number(m.strategy_sharpe).toFixed(2)}</td></tr>`;
    }).join("");
  }

  document.getElementById("run").addEventListener("click", runForecast);
  document.getElementById("compare").addEventListener("click", loadCompare);
  document.getElementById("ticker").addEventListener("keydown", (event) => {
    if (event.key === "Enter") runForecast();
  });
  runForecast();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(DASHBOARD_HTML)
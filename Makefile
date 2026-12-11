.PHONY: install test lint backtest forecast api docker

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .

backtest:
	stockforecast backtest --ticker SPY --start 2018-01-01 --test-days 750 \
		--json results/spy_metrics.json --plot results/spy_backtest.png

forecast:
	stockforecast forecast --ticker SPY --days 5 --model ensemble --out results/forecast.csv

api:
	uvicorn app.api:app --reload --port 8000

docker:
	docker build -t stockforecast .
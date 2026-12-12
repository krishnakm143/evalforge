.PHONY: install test lint format run serve evaluate demo baseline docker clean

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests

run serve:
	uvicorn evalforge.api:app --reload --port 8000

evaluate:
	python -m evalforge.evaluate

demo:
	evalforge run data/suites/support_bot.yaml -t demo:support-v2 --no-cache --json out/v2.json --html out/v2.html || true
	evalforge compare data/baselines/support_bot.json out/v2.json --html out/compare.html || true

baseline:
	evalforge run data/suites/support_bot.yaml --no-cache -q --json data/baselines/support_bot.json
	evalforge run data/suites/json_extraction.yaml --no-cache -q --json data/baselines/json_extraction.json
	evalforge run data/suites/order_agent.yaml --no-cache -q --json data/baselines/order_agent.json

docker:
	docker build -t evalforge .

clean:
	rm -rf .evalforge_cache .evalforge_runs out .pytest_cache .ruff_cache

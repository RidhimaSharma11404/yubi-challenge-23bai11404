.PHONY: run run-local full test test-slow ui lint lock

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,$(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python3))
IMAGE_NAME ?= fairmark-hb:latest

run:
	docker build -t $(IMAGE_NAME) .
	docker run --rm --network none $(IMAGE_NAME)

run-local:
	$(PYTHON) -m pytest -q -m "not slow"
	$(PYTHON) -m src.cli benchmark --profile run --out-dir docs/results_run

full:
	$(PYTHON) -m src.cli benchmark --profile full --out-dir docs/results

test:
	$(PYTHON) -m pytest -q -m "not slow"

test-slow:
	$(PYTHON) -m pytest -q -m "slow"

ui:
	$(PYTHON) -m streamlit run src/app.py

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src

lock:
	$(PYTHON) -m uv lock

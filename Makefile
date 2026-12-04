.PHONY: install test lint typecheck cover integration schemas reference build clean all

PY ?= python

install:
	$(PY) -m pip install -e ".[all,dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests examples

typecheck:
	$(PY) -m mypy --strict src/atliq

cover:
	$(PY) -m coverage run -m pytest
	$(PY) -m coverage report --skip-covered --fail-under=85

# needs live containers: ATLIQ_RAG_URL, ATLIQ_RAG_KEY, ATLIQ_AB_URL, ATLIQ_AB_KEY and/or Docker for Postgres
integration:
	$(PY) -m pytest -m integration

# regenerate the JSON Schemas of the agent and pipeline specs, and docs/reference.md
schemas:
	$(PY) -m atliq.agents.spec.schema
	$(PY) -m atliq.rag.spec

reference:
	$(PY) scripts/gen_reference.py > docs/reference.md

build:
	uv build --wheel

all: lint typecheck test

clean:
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache

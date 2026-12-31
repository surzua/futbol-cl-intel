.PHONY: sync test lint format check benchmark capture-rss pull-shadow-rss pull-shadow-all radar-dry-run extract-news clean

sync:
	uv sync

test:
	uv run pytest -v

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

check: lint test

benchmark:
	uv run python -m evaluacion.validacion --seasons 2022 2023 2024 2025 2026 --min-train 240 --retrain-days 7

capture-rss:
	uv run python -m ingesta.rss

pull-shadow-rss:
	mkdir -p data/raw/rss
	git fetch origin data-shadow
	git show origin/data-shadow:rss/noticias_raw.jsonl > data/raw/rss/noticias_raw.jsonl

pull-shadow-all: pull-shadow-rss
	mkdir -p data/interim
	git show origin/data-shadow:interim/eventos_deduplicados.jsonl > data/interim/eventos_deduplicados.jsonl 2>/dev/null || rm -f data/interim/eventos_deduplicados.jsonl
	git show origin/data-shadow:interim/extractor_state.json > data/interim/extractor_state.json 2>/dev/null || rm -f data/interim/extractor_state.json

radar-dry-run:
	uv run python -m noticias.extractor --dry-run

extract-news:
	uv run python -m noticias.extractor

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

.PHONY: sync test lint format check benchmark benchmark-xg build-squads backfill-odds fetch-odds eval-multimodal capture-rss pull-shadow-rss pull-shadow-all radar-dry-run extract-news freeze-snapshots freeze-snapshots-dry-run radar-report clean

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

benchmark-xg:
	uv run python -m evaluacion.validacion --seasons 2022 2023 2024 2025 2026 --min-train 240 --retrain-days 7 --eval-xg --calibrar-temperatura

build-squads:
	uv run python -m features.planteles --stdout

backfill-odds:
	uv run python -m ingesta.odds --backfill-espn --seasons 2022 2023 2024 2025 2026

fetch-odds:
	uv run python -m ingesta.odds --fetch-upcoming

eval-multimodal:
	uv run python -m evaluacion.calibracion

capture-rss:
	uv run python -m ingesta.rss

pull-shadow-rss:
	mkdir -p data/raw/rss
	git fetch origin data-shadow
	git show origin/data-shadow:rss/noticias_raw.jsonl > data/raw/rss/noticias_raw.jsonl

pull-shadow-all: pull-shadow-rss
	mkdir -p data/interim data/processed/snapshots data/reports
	git show origin/data-shadow:interim/eventos_deduplicados.jsonl > data/interim/eventos_deduplicados.jsonl 2>/dev/null || rm -f data/interim/eventos_deduplicados.jsonl
	git show origin/data-shadow:interim/extractor_state.json > data/interim/extractor_state.json 2>/dev/null || rm -f data/interim/extractor_state.json
	git show origin/data-shadow:processed/predicciones_shadow.jsonl > data/processed/predicciones_shadow.jsonl 2>/dev/null || rm -f data/processed/predicciones_shadow.jsonl
	git show origin/data-shadow:processed/cuotas_shadow.jsonl > data/processed/cuotas_shadow.jsonl 2>/dev/null || rm -f data/processed/cuotas_shadow.jsonl
	git show origin/data-shadow:processed/planteles_xi.json > data/processed/planteles_xi.json 2>/dev/null || rm -f data/processed/planteles_xi.json
	git show origin/data-shadow:reports/radar_latest.md > data/reports/radar_latest.md 2>/dev/null || rm -f data/reports/radar_latest.md
	git archive origin/data-shadow processed/snapshots 2>/dev/null | tar -x -C data 2>/dev/null || true

radar-dry-run:
	uv run python -m noticias.extractor --dry-run

extract-news:
	uv run python -m noticias.extractor

freeze-snapshots-dry-run:
	uv run python -m features.runner --dry-run

freeze-snapshots:
	uv run python -m features.runner

radar-report:
	uv run python -m reportes.radar --output-md data/reports/radar_latest.md --output-html data/reports/radar_latest.html --stdout

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

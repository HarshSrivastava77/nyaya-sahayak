.PHONY: install lint test run eval docker-up ingest

RUN ?= baseline
MODE ?= baseline
EVAL_ARGS ?=

install:
	uv sync
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

lint:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest -q

run:
	uv run uvicorn nyaya.api.main:app --host 0.0.0.0 --port 8000

eval:
	uv run python eval/run_retrieval_eval.py --mode $(MODE) --name $(RUN) $(EVAL_ARGS)
	uv run python eval/run_ragas.py --mode $(MODE) --name $(RUN) $(EVAL_ARGS)
	uv run python eval/run_refusal_eval.py --mode $(MODE) --name $(RUN) $(EVAL_ARGS)
	uv run python eval/make_table.py

docker-up:
	docker compose --profile app up -d

ingest:
	uv run python scripts/ingest.py

.PHONY: sync-evals generate-predictions eval-patches record-results site run-evals

ifneq (,$(wildcard .env))
include .env
export
endif

# LLM endpoint; override via .env or the command line.
export ANTHROPIC_BASE_URL ?= https://your-llm-endpoint.example.com
export AGENT_MODEL ?= claude-sonnet-4-6

EVAL_DATASET ?= SWE-bench/SWE-bench_Lite
EVAL_SPLIT ?= test
EVAL_LIMIT ?= 1
MAX_WORKERS ?= 2
RUN_ID ?= $(shell date -u +%Y%m%d-%H%M%S)
NOTES ?=

PREDICTIONS := results/predictions/predictions.jsonl

sync-evals:
	uv sync --group eval

generate-predictions:
	uv run --group eval python -m evaluation.run \
		--dataset $(EVAL_DATASET) \
		--split $(EVAL_SPLIT) \
		--limit $(EVAL_LIMIT) \
		--output $(PREDICTIONS)

eval-patches:
	uv run --group eval python -m swebench.harness.run_evaluation \
		--dataset_name $(EVAL_DATASET) \
		--predictions_path $(PREDICTIONS) \
		--max_workers $(MAX_WORKERS) \
		--run_id $(RUN_ID)

# Archive the run under results/runs/$(RUN_ID), append to results/history.jsonl
# and rebuild the GitHub Pages site in ../docs.
record-results:
	uv run --group eval python -m evaluation.record \
		--run-id $(RUN_ID) \
		--report spec-agent.$(RUN_ID).json \
		--predictions $(PREDICTIONS) \
		--model $(AGENT_MODEL) \
		--dataset $(EVAL_DATASET) \
		--split $(EVAL_SPLIT) \
		--notes "$(NOTES)"

site:
	uv run python -c "from evaluation.record import *; build_site(_read_jsonl(HISTORY), DOCS_DIR)"

run-evals: generate-predictions eval-patches record-results

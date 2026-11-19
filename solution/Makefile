.PHONY: sync-evals generate-predictions eval-patches run-evals

EVAL_DATASET ?= SWE-bench/SWE-bench_Lite
EVAL_SPLIT ?= test
EVAL_LIMIT ?= 1
MAX_WORKERS ?= 2
RUN_ID ?= spec-agent-local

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

run-evals: generate-predictions eval-patches

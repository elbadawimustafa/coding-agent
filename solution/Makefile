PYTHON := python3
EVAL_DATASET ?= princeton-nlp/SWE-bench_Lite
EVAL_SPLIT ?= test
MAX_WORKERS ?= 2

.PHONY: sync-evals run-evals

sync-evals:
	uv sync --group eval



# Run SWE-bench evaluations
run-evals:
	$(PYTHON) -m evals.run \
		--dataset $(EVAL_DATASET) \
		--split $(EVAL_SPLIT) \
		--max-workers $(MAX_WORKERS)
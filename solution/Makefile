.PHONY: deps test generate-predictions eval-patches record-results render-results run-evals examples examples-review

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
# Results view: md (results/README.md), site (../docs/index.html for GitHub Pages) or both.
RESULTS_FORMAT ?= md

PREDICTIONS := results/predictions/predictions.jsonl

# Install every dependency group (dev, eval) exactly as locked; fails if uv.lock is
# out of date with pyproject.toml. Other targets also install on first use via uv run.
deps:
	@command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
	@command -v docker >/dev/null || echo "warning: docker not found; make eval-patches needs it" >&2
	uv sync --all-groups --locked

test:
	uv run --group dev python -m pytest tests -q

generate-predictions:
	uv run --group eval python -m evaluation.run \
		--dataset $(EVAL_DATASET) \
		--split $(EVAL_SPLIT) \
		--limit $(EVAL_LIMIT) \
		--output $(PREDICTIONS)

eval-patches:
	uv run --group eval python -m evaluation.harness \
		--dataset_name $(EVAL_DATASET) \
		--predictions_path $(PREDICTIONS) \
		--max_workers $(MAX_WORKERS) \
		--run_id $(RUN_ID)

# Archive the run under results/runs/$(RUN_ID), append to results/history.jsonl
# and render the results view(s) chosen by RESULTS_FORMAT.
record-results:
	uv run --group eval python -m evaluation.record \
		--run-id $(RUN_ID) \
		--report spec-agent.$(RUN_ID).json \
		--predictions $(PREDICTIONS) \
		--model $(AGENT_MODEL) \
		--dataset $(EVAL_DATASET) \
		--split $(EVAL_SPLIT) \
		--notes "$(NOTES)" \
		--format $(RESULTS_FORMAT)

# Re-render the results view(s) from results/history.jsonl without running evals.
render-results:
	uv run python -c "from evaluation.record import HISTORY, _read_jsonl, render; print(*render(_read_jsonl(HISTORY), '$(RESULTS_FORMAT)'), sep='\\n')"

run-evals: generate-predictions eval-patches record-results

# Run the spec examples (examples/<spec>.md) through the CLI, without and with the
# LLM review at done. Output goes to output/<spec>/ and output/<spec>-review/, wiped
# before each run, so the two can be compared side by side.
#   make example-zebra            make review-example-zebra
#   make examples                 make examples-review
EXAMPLES := $(basename $(notdir $(wildcard examples/*.md)))

example-%:
	rm -rf output/$*
	uv run spec-agent examples/$*.md output/$* --review off

review-example-%:
	rm -rf output/$*-review
	uv run spec-agent examples/$*.md output/$*-review --review always

examples: $(addprefix example-,$(EXAMPLES))

examples-review: $(addprefix review-example-,$(EXAMPLES))

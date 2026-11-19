# spec-agent

An LLM-powered coding agent that turns a plain-language specification into an installable package, and fixes GitHub issues when run against SWE-bench.

## How to run

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Docker, only for grading SWE-bench runs (`make eval-patches`)
- An Anthropic API key

### Setup

```bash
# solution/.env is loaded by the Makefile; pass it to uv run with --env-file
ANTHROPIC_BASE_URL=https://your-llm-endpoint.example.com
ANTHROPIC_API_KEY=your-key-here
```

```bash
# Install every dependency from uv.lock (fails if the lock is stale; warns if Docker is missing)
make deps
```

### Running the agent

```bash
# Using uv
uv run --env-file .env spec-agent examples/calculator.md output/calculator

# Review the work before finishing: auto (default, large changes only), always, off
uv run --env-file .env spec-agent examples/zebra.md output/zebra --review always

# Cap the run (default: no cap) or pick a model (default: $AGENT_MODEL, else Sonnet 4.6)
uv run --env-file .env spec-agent examples/zebra.md output/zebra --max-iterations 30 --model claude-sonnet-4-6

# With verbose logging to see the agent's reasoning
uv run --env-file .env spec-agent examples/zebra.md output/zebra -v

# Using make: one example spec, into output/<spec>/ (wiped before each run)
make example-zebra            # review off
make review-example-zebra     # review always, into output/zebra-review/

# Using make: every spec in examples/, without and with review, to compare side by side
make examples
make examples-review
```

### Running evals

```bash
# The whole pipeline: solve, grade in Docker, record
make run-evals

# Or step by step, with the same RUN_ID for grading and recording
make generate-predictions                 # run the agent on each instance, write results/predictions/
make eval-patches RUN_ID=my-run           # grade the patches in Docker (needs Docker running)
make record-results RUN_ID=my-run         # archive the run and regenerate the results view

# Re-render the results view from history, without running anything
make render-results

# Options, on any of the above
make run-evals EVAL_LIMIT=5                 # number of instances (default 1)
make run-evals NOTES="after review change"  # label the run in the results view
make run-evals RESULTS_FORMAT=both          # md (results/README.md), site (docs/index.html) or both
make run-evals MAX_WORKERS=4                # parallel grading containers (default 2)
make run-evals AGENT_MODEL=claude-sonnet-4-6   # model for the agent
make run-evals EVAL_DATASET=SWE-bench/SWE-bench_Lite EVAL_SPLIT=test RUN_ID=my-run
```

Each run is archived under `results/runs/<id>/` and added to `results/history.jsonl`. Conversations are saved per instance in `results/predictions/transcripts/`.

### Running tests

```bash
# Using make
make test

# Or directly
uv run --group dev python -m pytest tests/ -v
```

## Rationale & design decisions

The agent is single-shot: nobody reviews its work or tells it to try again. So it has to check and critique its own work until the answer is as good as it can make it. Most changes serve that goal: let it run as long as it is making progress, give it a reviewer, and keep its context and token use under control.

### Why these tools?

Six tools: `write_file`, `edit_file`, `read_file`, `list_files`, `execute_command` and `done`. Write, run, read the output, fix: that loop covers most work, and `execute_command` handles the rest (installs, tests, grep).

`edit_file` was added for existing code. Rewriting a 2,000-line file to change one line is slow and risks breaking the patch, so the agent now replaces an exact snippet instead. In the first live run it picked `edit_file` for targeted changes without being told to.

### Why this architecture?

- **`tools.py`**: tool schemas and execution, kept inside the working directory.
- **`agent.py`**: the loop. It calls the model, runs tools, and decides when the run is finished.
- **`review.py`**: the optional reviewer, run when the agent says it is done.
- **`cli.py`**: argument parsing and wiring.
- **`evaluation/`**: SWE-bench adapter, runner, grading harness and results recording.

Each piece can be tested on its own. The tools don't know about the model, and the review knows only the task and the code.

### Design choices

- **Only `done` ends a run.** Before, a reply without a tool call counted as success, so the agent could stop halfway. Now it gets a reminder to finish, and after three it fails honestly.
- **Completion checks.** When the agent calls `done`, plain code checks the result first. On SWE-bench it rejects an empty diff, test-only changes and leftover scratch files. These checks are cheap and give the same answer every time.
- **Reviewer at `done`.** A second model call with a fresh context reads the task, the diff and the touched files. Only serious, confident findings go back to the agent, and a second round checks whether they were fixed. On zebra it caught a broken pytest fixture that the agent then fixed, at the cost of 2 calls and about 45s.
- **Review large changes by default.** Small fixes skip the review. Changes of 100+ lines or 5+ files always get one, because a large one-shot change is where quality slips. `--review always` or `--review off` overrides this.
- **No iteration cap.** A long task should not be cut off halfway. Instead, a run stops after 30 failed tool calls without a file change, with a warning at 15. SWE-bench runs keep 50 iterations so they stay comparable with the baseline.
- **Budget notes.** When a run does have a cap, the agent is told how much budget is left from 70% onwards, and to wrap up from 80%. Added because the astropy run found its fix early and then spent every remaining iteration on something else.
- **Keeping context small.** Long command output keeps its start and end, where pytest prints the summary. `read_file` returns numbered pages of up to 2,000 lines. The reviewer has a size budget, and it reuses its verdict when nothing has changed.
- **Retries.** API calls retry 8 times with backoff. One rate-limit error used to end a SWE-bench instance with an empty patch.
- **Scratch files.** On SWE-bench the agent writes scripts to a git-ignored `.agent_scratch/`, and leftover files are removed after every run. The astropy baseline had shipped its `test_fix.py` in the patch.
- **Isolation.** File tools stay inside the working directory; a prefix check that let a sibling folder through was fixed. `execute_command` only has a small blocklist and runs on the host, which is the weakest part (see guardrails below).

## Development methodology

I built this with Claude Code (Opus 5.5), with up to three sessions in parallel: one on the agent, one on the SWE-bench pipeline, one on run hygiene. Each session owned a set of files, and they messaged each other before touching anything outside them.

1. **Picked the first fixes.** Precise edits, a completion gate and context limits, the gaps most likely to hurt correctness.
2. **Built the eval loop.** I got SWE-bench running end to end on one instance and used that run to decide what to fix.
3. **Strict review rules.** Every reviewer finding needs a file and line, a concrete failure, and a check against the code before it's filed. Similar rules were used to prune low-value tests.
4. **Small, tested commits.** Every change was committed on its own with its tests, and each commit passes the suite.

Where I steered: review was made optional because it costs model calls, then on by default for large changes. The iteration cap was removed, with a stall stop instead.

## Observations

- **The environment mattered more than the prompt.** On astropy the agent found the one-line fix early, then spent 50 iterations trying to import a package whose C extensions weren't built. The patch still passed.
- **Checks that only run on `done` can be skipped.** That astropy run never called `done`, so its scratch file went into the patch. Cleanup now runs after every run.
- **Fail-open guards hide bugs.** A crashing review was set to accept `done`, so on the first zebra run the review silently did nothing: it was diffing the wrong git repo. A log line found it.
- **Review finds real defects, but the sample is small.** Zebra with review: 1 fixed finding, 26 tests, correct answer. Zebra without review: 27 tests, also correct.
- **Parallel agents need clear ownership.** Splitting files between sessions avoided conflicts. A shared index nearly mixed one session's changes into another's commit.

## Quality assessment

1. **Unit tests (89).** They cover the tools, the loop's stop rules, the reviewer and the SWE-bench checks, with a mocked model and real git repos. Each test was checked to fail if the line it covers is removed, and duplicates were merged.
2. **Live runs.** Calculator: 51 generated tests pass, every spec example correct. Zebra: 27 tests without review, 26 with, both with the correct answer.
3. **SWE-bench Lite.** Baseline on `astropy__astropy-12907`: resolved (2/2 tests that should start passing, 13/13 that should keep passing), but it hit the 50-iteration cap and shipped a scratch file.

What changed because of these findings:
- **The astropy run** led to the budget notes, scratch-file cleanup and stricter completion checks.
- **A smoke run that created `.venv/`** led to rejecting any new top-level folder.
- **The silent review failure** led to the enclosing-repo fix.

## Reflections

### What I would do differently

Get SWE-bench grading fast before anything else. Building arm64 images took about 45 minutes, and a Docker timeout lost the baseline's summary, so no change has been measured against it yet. I'd also run the agent inside the instance image from day one, so it can run the repo's real tests.

### Possible improvements

This is meant to be an evals-led solution, so the first priority is making SWE-bench fast and reliable.

**The challenge so far.** Prebuilt images are x86-only, so on arm64 the harness builds its own. That took about 45 minutes for one instance, and slow Docker listings timed out and lost the run summary. The baseline is resolved but unrecorded, and the agent's later changes haven't been scored yet.

**Next, in order:**
1. **Record the baseline** from the per-instance logs, then run the "after" on the same instance.
2. **Speed up grading.** Keep instance images between runs (`--cache_level instance`), and use the Modal backend or sb-cli to scale past a handful of instances.
3. **Feed results into each iteration.** Every run already exports to markdown and a site. Make that the place where each change is judged.
4. **Run the agent inside the instance image** with a per-command timeout, so it can run the repo's tests. This was the main cause of the baseline's wasted iterations.
5. **Measure review on and off** on the same instances, before trusting it.

**Then the agent itself:**
- **Review until clean.** Keep going over the lower-severity findings too, not only the serious ones, until a round comes back empty.
- **Subagents.** One to plan before coding, and others to explore or run tests in parallel. Each keeps its own context, so the main run stays focused and faster.
- **Context and tokens.** Clip old tool results, add prompt caching, and fix `list_files`, which currently lists all of `.git`. Clipping matters more now that runs have no cap.
- **A better first message.** Start with a short summary of the repo: layout, README, test command. Also ask for independent tool calls to be made together.

**Guardrails** (from the guardrail articles: Ran the Builder on hooks, CodeRabbit, OWASP):
- **Sandbox `execute_command`.** It runs on the host with a substring blocklist, which these articles agree is easy to bypass.
- **Keep the API key out of commands.** The agent's shell can read it today.
- **Treat the issue and repo text as data.** Tell the main agent this, as the reviewer prompt already does.
- **Make critical rules into checks.** Rules that must always hold become code checks around each tool call. Prompt rules are followed most of the time, but not every time.
- **Add a token or cost budget.** Uncapped runs have none today.

### What I would do next

Record the astropy baseline and run the same instance on the current code. Every change since the baseline is meant to improve correctness, and that comparison is the first real evidence of whether it did.

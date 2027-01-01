# spec-agent

A coding agent that turns a plain-language specification into an installable Python package. It can also fix GitHub issues, and is evaluated that way on SWE-bench.

Give it a Markdown spec and an empty directory. It writes the code and tests, runs them, and keeps fixing until the work passes its own checks.

## How it works

- **Tool loop.** The model works with six tools: write, edit, read and list files, run commands, and `done`. Only `done` finishes a run.
- **Completion checks.** In SWE-bench runs, plain code rejects empty diffs, test-only changes and leftover scratch files.
- **Self-review.** For large changes, a second model call with fresh context reviews the work, and serious findings go back to the agent to fix.
- **Stall detection.** Runs have no iteration cap by default. They stop after 30 failed tool calls without a file change.

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and an Anthropic API key.

Create `solution/.env`:

```bash
ANTHROPIC_API_KEY=your-key-here
# Optional: use a different model or LLM endpoint
# AGENT_MODEL=claude-sonnet-4-6
# ANTHROPIC_BASE_URL=https://your-llm-endpoint.example.com
```

The default model is `claude-sonnet-4-6`. Set `AGENT_MODEL` if you want another model, or if your endpoint uses different model IDs.

Then run the agent on an example spec:

```bash
cd solution
make deps
uv run --env-file .env spec-agent examples/calculator.md output/calculator
```

> **Warning:** the agent runs shell commands on your machine with only a small blocklist, not a sandbox. Use it with specs you trust, or inside a container or VM.

## Tests and evals

From `solution/`:

```bash
make test        # unit tests, no API key needed
make run-evals   # solve and grade SWE-bench Lite instances (needs Docker)
```

## Layout

| Path | Contents |
| --- | --- |
| `solution/spec_agent/` | The agent: loop, tools, reviewer and CLI |
| `solution/evaluation/` | SWE-bench adapter, runner, grading and results |
| `solution/examples/` | Example specs |
| `solution/tests/` | Unit tests |

See [solution/README.md](solution/README.md) for all options, design decisions, observations and known limitations.

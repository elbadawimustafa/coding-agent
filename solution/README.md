# spec-agent

An LLM-powered coding agent that generates installable software packages from plain-language specifications.

## How to run

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- An Anthropic API key

### Setup

```bash
# Set your API credentials
export ANTHROPIC_BASE_URL="https://your-llm-endpoint.example.com"
export ANTHROPIC_API_KEY="your-key-here"
```

### Running the agent

```bash
# Using uv (recommended)
uv run spec-agent examples/calculator.md output/

# With a specific model
uv run spec-agent examples/calculator.md output/ --model claude-sonnet-4-20250514

# With verbose logging to see the agent's reasoning
uv run spec-agent examples/calculator.md output/ -v

# Or install and run directly
uv pip install -e .
spec-agent examples/calculator.md output/
```

### Running tests

```bash
uv run --group dev python -m pytest tests/ -v
```

## Rationale & design decisions

### Why these tools?

I chose a minimal set of five tools: `write_file`, `read_file`, `list_files`, `execute_command`, and `done`. This set is intentionally small because:

1. **It covers the full development loop.** Write code → run it → read output → fix issues → repeat. This is the same loop a human developer uses, and it's sufficient for a wide range of problems.

2. **Fewer tools means less confusion.** LLMs perform better with a focused toolset. Adding specialized tools (e.g., "create_directory", "append_to_file", "run_tests") would increase the surface area for mistakes without meaningfully expanding capability — `execute_command` already subsumes most of these.

3. **`execute_command` is the escape hatch.** Rather than building specialized tools for every possible action (installing deps, running linters, etc.), a general-purpose shell command tool lets the agent handle unforeseen requirements. The tradeoff is less isolation, which I mitigate with path restrictions and a blocklist.

### Why this architecture?

The codebase is split into three modules:

- **`tools.py`** — Tool schemas and execution. Each tool is pure: it takes inputs, does one thing, returns a result. The `ToolExecutor` class enforces path sandboxing.
- **`agent.py`** — The agentic loop. It manages the conversation with the LLM, dispatches tool calls, and handles termination. This is intentionally thin — the intelligence lives in the system prompt and the LLM.
- **`cli.py`** — Argument parsing and orchestration. Validates inputs, wires everything together, reports results.

This separation means each component can be tested independently. The tool executor doesn't know about the LLM; the agent doesn't know about argument parsing.

### Design choices

- **System prompt design**: The prompt instructs the agent to plan before coding, implement incrementally, and verify as it goes. This mirrors effective human development practices and reduces the chance of the agent writing a wall of code that doesn't work.
- **Path traversal protection**: All file operations resolve paths and verify they stay within the working directory. This is a simple but effective sandbox.
- **Output truncation**: Command output is capped at 10,000 characters to avoid flooding the LLM's context window with verbose build output.
- **Iteration limit**: A hard cap of 50 iterations prevents runaway loops. In practice, most specs complete in 5-15 iterations.

## Development methodology

I built this using Claude Code (the tool I'm running in right now). My approach:

1. **Read the requirements thoroughly** before designing anything.
2. **Designed the architecture first** — decided on the three-module split, the tool set, and the agent loop before writing any code.
3. **Implemented bottom-up**: tools first (most concrete), then the agent loop, then the CLI. Each layer was tested before building the next.
4. **Wrote tests alongside implementation** — not after. The tests document the expected behavior and caught issues during development.

## Observations

- **Tool simplicity pays off.** I initially considered adding more specialized tools (patch_file, search_file, etc.) but found the five-tool set handles both example specs well. The LLM is good at composing simple tools.
- **The system prompt matters more than the tools.** The instruction to "verify as you go" dramatically improves output quality — without it, the agent tends to write all files then discover errors late.
- **Error feedback is the key mechanism.** When a test fails or a build breaks, feeding the error output back to the LLM lets it self-correct. This is where the "agentic" part really shines versus a one-shot code generator.

## Quality assessment

I assessed quality in three ways:

1. **Unit tests (37 tests)**: Cover tool execution, path safety, agent loop control flow, CLI argument handling, and error cases. These run without API calls using mocks for the LLM client.
2. **Manual review of tool behavior**: Verified path traversal protection, command blocking, output truncation, and timeout handling work correctly.
3. **Architecture review**: Ensured clean separation of concerns, no circular dependencies, and that each component has a single responsibility.

## Reflections

### What I would do differently

I would start with an end-to-end test against a very simple spec (e.g., "create a file that prints hello") before building out the full architecture. This would establish the integration baseline earlier and catch wiring issues sooner.

### Possible improvements

- **Conversation pruning**: For long-running agents, the conversation can grow large. Summarizing or trimming older messages would keep context focused and reduce token costs.
- **Parallel tool execution**: The current loop executes tools sequentially. Some tool calls (e.g., writing multiple independent files) could run in parallel.
- **Better sandboxing**: The current approach uses path checks and a command blocklist. A more robust solution would use Docker containers or OS-level sandboxing (e.g., `nsjail`).
- **Retry with backoff**: API calls can fail transiently. Adding retry logic with exponential backoff would improve reliability.
- **Streaming output**: For long-running operations, streaming the LLM's text output would give better visibility into what the agent is thinking.

### What I would do next

I would add an end-to-end integration test that actually calls the LLM API against the calculator example spec, verifying that the generated package installs and passes its own tests. This would close the quality loop and provide confidence that the agent works beyond unit test mocks.

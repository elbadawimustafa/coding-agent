"""Core agent loop: the orchestrator that drives spec-to-code generation.

The agent follows the classic agentic loop:
1. Send the specification + conversation history to the LLM
2. If the LLM returns tool calls, execute them and append results
3. If the LLM returns a stop signal (the 'done' tool), exit
4. Repeat until done or max iterations reached

The loop is intentionally simple — complexity lives in the system prompt
(which teaches the LLM *how* to be a good coding agent) and in the tools
(which give it the ability to act on the environment).
"""

from __future__ import annotations

import itertools
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import anthropic

from .review import ReviewCheck, ReviewRound
from .tools import TOOL_SCHEMAS, ToolExecutor, ToolResult

logger = logging.getLogger(__name__)

# Sensible defaults
# AGENT_MODEL overrides the default for the CLI and the eval harness alike.
DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-4-6")
# Runs have no iteration cap by default, so a long task is not cut short. An
# uncapped run stops instead after this many failed tool calls with no successful
# file change in between: it is going in circles, not making progress.
MAX_FAILURES_WITHOUT_PROGRESS = 30
STALL_WARNING_NOTE = (
    "{failures} tool calls have failed since you last changed a file. If the current "
    "approach is blocked, change approach; if the task is complete, call `done`. The run "
    "stops after {limit} failures without a file change."
)
# The SDK retries 408/409/429/5xx (including 529 overloaded) and connection errors
# with exponential backoff; its default of 2 is too few for long eval runs.
API_MAX_RETRIES = 8

# Returns None when the work is acceptable, or a message telling the model what is
# still wrong. Called with the agent's working directory when it calls `done`.
CompletionCheck = Callable[[Path], "str | None"]

ReviewMode = Literal["auto", "always", "off"]

# A successful call to one of these is progress for the stall rule.
FILE_CHANGING_TOOLS = frozenset({"write_file", "edit_file"})

NO_TOOL_CALL_NUDGE = (
    "You ended your turn without calling a tool. If the task is complete and verified, "
    "call `done` with a summary. Otherwise continue working with the available tools."
)
# Past these fractions of max_iterations, tool results carry a budget note, so a run
# that has its fix in place finishes instead of spending the rest of its budget.
BUDGET_NOTICE_FRACTION = 0.7
BUDGET_WRAP_UP_FRACTION = 0.8
BUDGET_WRAP_UP_NOTE = (
    "Your iteration budget is nearly spent. Fix any open completion-check or review "
    "findings, clean up scratch files, verify, and call `done`."
)
MAX_TOKENS_NUDGE = (
    "Your previous response hit the output token limit and was cut off, so any tool call "
    "in it was discarded. Continue in smaller steps: use `edit_file` for targeted changes "
    "instead of rewriting whole files, and write large files in parts."
)

SYSTEM_PROMPT = """\
You are an expert software engineer acting as an autonomous coding agent. Your task \
is to implement a complete, working software package based on a specification provided \
by the user.

## Your approach

1. **Plan first**: Before writing any code, briefly outline your implementation plan. \
Identify the key components, file structure, and any decisions you need to make.

2. **Implement incrementally**: Write files one at a time. Start with project \
configuration (e.g., pyproject.toml), then core modules, then tests.

3. **Verify as you go**: After writing code, run it. Execute tests after writing them. \
Fix any errors before moving on. Don't assume code works — prove it.

4. **Handle errors gracefully**: If a command fails or a test breaks, read the error \
output carefully, diagnose the issue, and fix it. Don't give up on the first error.

5. **Complete the loop**: When everything works — code is written, tests pass, the \
package installs and runs — call the `done` tool with a summary.

## Guidelines

- Use `edit_file` to change existing files; reserve `write_file` for new files.
- Write clean, idiomatic code with clear structure.
- Include all necessary configuration files (pyproject.toml, etc.) so the package is \
installable.
- Write meaningful tests that cover the requirements, including edge cases and error \
handling.
- Follow the specification precisely. Implement all stated requirements.
- If the spec is ambiguous, make a reasonable choice and document it.
- Do NOT use `eval()` or other unsafe patterns unless explicitly required.
- Prefer standard library solutions when they suffice.
"""


@dataclass
class AgentConfig:
    """Configuration for the agent."""

    model: str = DEFAULT_MODEL
    # None or 0: no cap (the default). A positive number caps the run.
    max_iterations: int | None = None
    # Only applies to uncapped runs; see MAX_FAILURES_WITHOUT_PROGRESS.
    max_failures_without_progress: int = MAX_FAILURES_WITHOUT_PROGRESS
    max_tokens: int = 16384
    system_prompt: str = SYSTEM_PROMPT
    api_max_retries: int = API_MAX_RETRIES
    # Optional gate on `done`; see CompletionCheck.
    completion_check: CompletionCheck | None = None
    # How many times `done` may be rejected by completion_check before the run ends
    # as a failure, and how many text-only turns get a nudge before the run gives up.
    max_done_rejections: int = 3
    max_no_tool_nudges: int = 3
    # LLM review of the changes at `done`, after completion_check passes. Each round
    # is an extra model call. "auto" reviews only large changes, which a one-shot
    # run most needs checked; "always" reviews every change; "off" never reviews.
    review: ReviewMode = "auto"
    review_model: str | None = None  # defaults to `model`
    review_max_rounds: int = 2

    def iteration_cap(self) -> int | None:
        """The iteration cap, or None for no cap."""
        return self.max_iterations or None


@dataclass
class AgentResult:
    """Result of an agent run."""

    success: bool
    summary: str
    iterations: int
    tool_calls: int
    review_rounds: list[ReviewRound] = field(default_factory=list)
    # The full conversation, kept so a failed run can be diagnosed afterwards.
    messages: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Agent:
    """LLM-powered coding agent that generates packages from specifications.

    The agent maintains a conversation with the LLM, providing it with tools
    to write files, execute commands, and explore the working directory. It
    runs in a loop until the LLM signals completion or the iteration limit
    is reached.
    """

    config: AgentConfig
    client: anthropic.Anthropic
    tool_executor: ToolExecutor
    messages: list[dict[str, Any]] = field(default_factory=list)
    _review: ReviewCheck | None = field(default=None, init=False, repr=False)

    @classmethod
    def create(
        cls,
        work_dir: Path,
        config: AgentConfig | None = None,
    ) -> Agent:
        """Factory method to create a fully-wired agent."""
        config = config or AgentConfig()
        client = anthropic.Anthropic(max_retries=config.api_max_retries)
        tool_executor = ToolExecutor(work_dir)
        return cls(config=config, client=client, tool_executor=tool_executor)

    def run(self, specification: str) -> AgentResult:
        """Run the agent loop to implement the given specification.

        Args:
            specification: The plain-language specification to implement.

        Returns:
            AgentResult with success status, summary, and statistics.
        """
        return self.run_task(
            f"Please implement the following specification as a complete, "
            f"working, installable package.\n\n"
            f"<specification>\n{specification}\n</specification>"
        )

    def run_task(self, prompt: str) -> AgentResult:
        """Run the agent loop with an arbitrary initial user prompt."""
        self.messages = [{"role": "user", "content": prompt}]
        self._review = (
            ReviewCheck(
                client=self.client,
                model=self.config.review_model or self.config.model,
                task=prompt,
                max_rounds=self.config.review_max_rounds,
                only_if_large=self.config.review == "auto",
            )
            if self.config.review != "off"
            else None
        )

        total_tool_calls = 0
        done_rejections = 0
        no_tool_nudges = 0
        cap = self.config.iteration_cap()
        # Failed tool calls since the last successful file change; only consulted
        # when there is no cap.
        failures_since_change = 0

        for iteration in itertools.count(1):
            if cap is not None and iteration > cap:
                break
            logger.info("Iteration %d/%s", iteration, cap or "no cap")

            response = self._call_llm()

            # Process the response blocks
            text_blocks = []
            tool_uses = []
            for block in response.content:
                if block.type == "text":
                    logger.info("Agent: %s", block.text[:200])
                    text_blocks.append(block)
                elif block.type == "tool_use":
                    tool_uses.append(block)

            # A response cut off at max_tokens can end in a half-written tool call.
            # Keep the text, drop the calls, and ask for smaller steps.
            if getattr(response, "stop_reason", None) == "max_tokens":
                logger.warning("Response hit max_tokens; discarding %d tool call(s)", len(tool_uses))
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": text_blocks or [{"type": "text", "text": "(output truncated)"}],
                    }
                )
                self.messages.append({"role": "user", "content": MAX_TOKENS_NUDGE})
                continue

            # Ending a turn without a tool call is not completion: only `done` is.
            if not tool_uses:
                if no_tool_nudges >= self.config.max_no_tool_nudges:
                    logger.warning("Agent stopped calling tools without calling done")
                    return self._result(
                        False, "Agent stopped without calling done.", iteration, total_tool_calls
                    )
                no_tool_nudges += 1
                logger.info("No tool calls in response; nudging (%d)", no_tool_nudges)
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or [{"type": "text", "text": "(no response)"}],
                    }
                )
                self.messages.append({"role": "user", "content": NO_TOOL_CALL_NUDGE})
                continue

            # Append the assistant message as-is
            self.messages.append({"role": "assistant", "content": response.content})

            # Execute each tool and collect results. A `done` call is answered after
            # the rest of the batch has run, so its completion check sees their effects.
            tool_results: list[dict[str, Any]] = []
            done_index: int | None = None
            done_summary = None

            for tool_use in tool_uses:
                logger.info(
                    "Tool call: %s(%s)",
                    tool_use.name,
                    _summarize_input(tool_use.input),
                )

                if tool_use.name == "done":
                    done_summary = tool_use.input.get("summary", "Done")
                    done_index = len(tool_results)
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_use.id})
                    continue

                result = self.tool_executor.execute(tool_use.name, tool_use.input)
                total_tool_calls += 1
                if result.is_error:
                    failures_since_change += 1
                elif tool_use.name in FILE_CHANGING_TOOLS:
                    failures_since_change = 0

                logger.info(
                    "Tool result: %s (error=%s, %d chars)",
                    result.output[:100],
                    result.is_error,
                    len(result.output),
                )

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": result.output,
                        "is_error": result.is_error,
                    }
                )

            rejection = None
            if done_index is not None:
                rejection = self._check_completion(done_summary)
                if rejection is None:
                    tool_results[done_index]["content"] = done_summary
                else:
                    logger.info("done rejected by completion check: %s", rejection)
                    tool_results[done_index]["content"] = (
                        f"Not done yet. The completion check failed:\n{rejection}\n"
                        "Fix this, then call `done` again."
                    )
                    tool_results[done_index]["is_error"] = True

            if note := self._budget_note(iteration, cap, failures_since_change):
                tool_results.append({"type": "text", "text": note})
            self.messages.append({"role": "user", "content": tool_results})

            if done_index is not None:
                if rejection is None:
                    return self._result(True, done_summary, iteration, total_tool_calls)
                done_rejections += 1
                if done_rejections > self.config.max_done_rejections:
                    return self._result(
                        False,
                        f"Completion check still failing after {done_rejections} attempts: {rejection}",
                        iteration,
                        total_tool_calls,
                    )

            limit = self.config.max_failures_without_progress
            if cap is None and failures_since_change >= limit:
                logger.warning("Stopping: %d failed tool calls without a file change", limit)
                return self._result(
                    False,
                    f"Stalled: {failures_since_change} failed tool calls without a file change",
                    iteration,
                    total_tool_calls,
                )

        return self._result(
            False, f"Reached maximum iterations ({cap})", cap, total_tool_calls
        )

    def _result(self, success: bool, summary: str, iterations: int, tool_calls: int) -> AgentResult:
        return AgentResult(
            success=success,
            summary=summary,
            iterations=iterations,
            tool_calls=tool_calls,
            review_rounds=list(self._review.rounds) if self._review else [],
            messages=list(self.messages),
        )

    def _budget_note(self, iteration: int, cap: int | None, failures: int) -> str | None:
        if cap is None:
            # No iteration budget to report; warn once the run looks stuck instead.
            limit = self.config.max_failures_without_progress
            if failures >= max(1, limit // 2):
                return STALL_WARNING_NOTE.format(failures=failures, limit=limit)
            return None
        limit = cap
        if iteration < limit * BUDGET_NOTICE_FRACTION:
            return None
        note = f"[iteration {iteration}/{limit}]"
        if iteration >= limit * BUDGET_WRAP_UP_FRACTION:
            note += " " + BUDGET_WRAP_UP_NOTE
        return note

    def _check_completion(self, done_summary: str) -> str | None:
        """Run completion_check, then the review if enabled. Neither can crash `done`.

        The review runs only once the cheap deterministic check passes, so a model
        call is never spent on a change that is already known to be unacceptable.
        """
        work_dir = self.tool_executor.work_dir
        check = self.config.completion_check
        if check is not None:
            try:
                rejection = check(work_dir)
            except Exception:
                logger.exception("completion_check raised; accepting done")
                rejection = None
            if rejection is not None:
                return rejection
        if self._review is None:
            return None
        try:
            return self._review(work_dir, done_summary)
        except Exception:
            logger.exception("review raised; accepting done")
            return None

    def _call_llm(self) -> anthropic.types.Message:
        """Make a single LLM API call with the current conversation state."""
        return self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.config.system_prompt,
            tools=TOOL_SCHEMAS,
            messages=self.messages,
        )


def _summarize_input(tool_input: dict[str, Any]) -> str:
    """Create a brief summary of tool input for logging."""
    parts = []
    for key, value in tool_input.items():
        if isinstance(value, str) and len(value) > 60:
            parts.append(f"{key}='{value[:60]}...'")
        else:
            parts.append(f"{key}={value!r}")
    return ", ".join(parts)

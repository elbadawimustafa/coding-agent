"""Tests for the agent loop.

These tests use a mock LLM client to verify the agent's control flow
without making real API calls. This lets us test:
- The iteration loop and stop condition
- Tool call dispatch and result handling
- Error recovery behavior
- Maximum iteration limits
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from spec_agent.agent import Agent, AgentConfig, AgentResult


def _make_text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _make_tool_use_block(
    tool_id: str, name: str, input_data: dict[str, Any]
) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=input_data)


def _make_response(*blocks: SimpleNamespace, stop_reason: str | None = None) -> SimpleNamespace:
    if stop_reason is None:
        stop_reason = (
            "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
        )
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


def _sent_messages(mock_client: MagicMock, call_index: int) -> list[dict[str, Any]]:
    """The messages list as it was when the Nth messages.create call was made.

    The agent keeps appending to the same list object, so call_args alone would show
    its final state; _scripted_client records a snapshot per call instead.
    """
    return mock_client.sent[call_index]


def _scripted_client(*responses: SimpleNamespace) -> MagicMock:
    """A mock client that returns *responses* in order and snapshots each request."""
    client = MagicMock()
    client.sent = []
    queue = list(responses)

    def create(**kwargs: Any) -> SimpleNamespace:
        client.sent.append(copy.deepcopy(kwargs["messages"]))
        return queue.pop(0)

    client.messages.create.side_effect = create
    return client


@pytest.fixture
def work_dir(tmp_path: Path) -> Path:
    d = tmp_path / "workspace"
    d.mkdir()
    return d


class TestAgentLoop:
    """Test the core agent iteration loop."""

    def test_single_iteration_done(self, work_dir: Path):
        """Agent calls done on first iteration — should complete immediately."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_response(
            _make_text_block("I'll finish now."),
            _make_tool_use_block("t1", "done", {"summary": "Nothing to do"}),
        )

        agent = Agent(
            config=AgentConfig(max_iterations=10),
            client=mock_client,
            tool_executor=MagicMock(),
        )
        result = agent.run("Test spec")

        assert result.success
        assert result.iterations == 1
        assert "Nothing to do" in result.summary

    def test_write_then_done(self, work_dir: Path):
        """Agent writes a file then signals done."""
        mock_client = MagicMock()

        # First call: write a file
        # Second call: signal done
        mock_client.messages.create.side_effect = [
            _make_response(
                _make_tool_use_block(
                    "t1", "write_file", {"path": "hello.py", "content": "print('hi')"}
                ),
            ),
            _make_response(
                _make_tool_use_block("t2", "done", {"summary": "Created hello.py"}),
            ),
        ]

        agent = Agent.create(work_dir=work_dir)
        agent.client = mock_client

        result = agent.run("Create hello.py")

        assert result.success
        assert result.iterations == 2
        assert result.tool_calls == 1  # write_file only; done doesn't count
        assert (work_dir / "hello.py").read_text() == "print('hi')"

    def test_max_iterations_reached(self, work_dir: Path):
        """Agent that never calls done should stop at max iterations."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_response(
            _make_tool_use_block("t1", "list_files", {"path": "."}),
        )

        agent = Agent.create(work_dir=work_dir, config=AgentConfig(max_iterations=3))
        agent.client = mock_client

        result = agent.run("Infinite loop spec")

        assert not result.success
        assert result.iterations == 3
        assert "maximum iterations" in result.summary.lower()

    def test_budget_notes_start_late_in_the_run(self, work_dir: Path):
        """From 70% of the budget tool results carry the count, from 80% a wrap-up note."""
        mock_client = _scripted_client(
            *[_make_response(_make_tool_use_block(f"t{i}", "list_files", {})) for i in range(10)]
        )
        agent = Agent.create(work_dir=work_dir, config=AgentConfig(max_iterations=10))
        agent.client = mock_client

        agent.run("spec")

        def last_text(call_index: int) -> str:
            content = _sent_messages(mock_client, call_index)[-1]["content"]
            return " ".join(b["text"] for b in content if b["type"] == "text")

        # Call N is sent after iteration N's results.
        assert last_text(6) == ""
        assert last_text(7) == "[iteration 7/10]"
        assert last_text(8).startswith("[iteration 8/10] Your iteration budget is nearly spent")

    def test_no_tool_calls_nudges_then_continues(self, work_dir: Path):
        """A text-only response is not completion: the agent is nudged and continues."""
        mock_client = _scripted_client(
            _make_response(_make_text_block("I think I'm finished.")),
            _make_response(_make_tool_use_block("t1", "done", {"summary": "Really done"})),
        )

        agent = Agent.create(work_dir=work_dir)
        agent.client = mock_client

        result = agent.run("Simple spec")
        assert result.success
        assert result.iterations == 2
        assert result.summary == "Really done"
        second_call = _sent_messages(mock_client, 1)
        assert second_call[-2]["role"] == "assistant"
        assert second_call[-1]["role"] == "user"
        assert "without calling a tool" in second_call[-1]["content"]

    def test_repeated_no_tool_calls_fails(self, work_dir: Path):
        """After the nudge budget is spent, a silent agent ends as a failure."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_response(
            _make_text_block("I'm done thinking."),
        )

        agent = Agent.create(work_dir=work_dir, config=AgentConfig(max_no_tool_nudges=2))
        agent.client = mock_client

        result = agent.run("Simple spec")
        assert not result.success
        assert result.iterations == 3
        assert "without calling done" in result.summary

    def test_max_tokens_discards_tool_calls_and_nudges(self, work_dir: Path):
        """A truncated response's tool calls are dropped, not executed."""
        mock_client = _scripted_client(
            _make_response(
                _make_text_block("Writing the file now"),
                _make_tool_use_block("t1", "write_file", {"path": "half.py"}),
                stop_reason="max_tokens",
            ),
            _make_response(_make_tool_use_block("t2", "done", {"summary": "ok"})),
        )

        agent = Agent.create(work_dir=work_dir)
        agent.client = mock_client

        result = agent.run("Spec")
        assert result.success
        assert result.tool_calls == 0
        assert not (work_dir / "half.py").exists()
        second_call = _sent_messages(mock_client, 1)
        assert [b.type for b in second_call[-2]["content"]] == ["text"]
        assert "output token limit" in second_call[-1]["content"]

    def test_tool_error_continues_loop(self, work_dir: Path):
        """Tool errors should not crash the agent — they're fed back to the LLM."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = [
            # First: try to read a non-existent file
            _make_response(
                _make_tool_use_block("t1", "read_file", {"path": "nope.txt"}),
            ),
            # Second: recover and signal done
            _make_response(
                _make_tool_use_block("t2", "done", {"summary": "Recovered from error"}),
            ),
        ]

        agent = Agent.create(work_dir=work_dir)
        agent.client = mock_client

        result = agent.run("Read missing file spec")
        assert result.success
        assert result.iterations == 2


class TestCompletionCheck:
    def test_rejected_done_continues_loop(self, work_dir: Path):
        """A failing completion check turns `done` into an error result."""
        seen: list[Path] = []

        def check(path: Path) -> str | None:
            seen.append(path)
            return None if (path / "fixed.txt").exists() else "fixed.txt is missing"

        mock_client = _scripted_client(
            _make_response(_make_tool_use_block("t1", "done", {"summary": "early"})),
            _make_response(
                _make_tool_use_block("t2", "write_file", {"path": "fixed.txt", "content": "x"}),
                _make_tool_use_block("t3", "done", {"summary": "now fixed"}),
            ),
        )

        agent = Agent.create(work_dir=work_dir, config=AgentConfig(completion_check=check))
        agent.client = mock_client

        result = agent.run("Spec")
        assert result.success
        assert result.summary == "now fixed"
        assert result.iterations == 2
        assert seen == [work_dir.resolve(), work_dir.resolve()]

        rejected = _sent_messages(mock_client, 1)[-1]["content"][0]
        assert rejected["is_error"] is True
        assert "fixed.txt is missing" in rejected["content"]

    def test_gives_up_after_max_rejections(self, work_dir: Path):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_response(
            _make_tool_use_block("t1", "done", {"summary": "trust me"}),
        )
        config = AgentConfig(completion_check=lambda _: "still broken", max_done_rejections=2)
        agent = Agent.create(work_dir=work_dir, config=config)
        agent.client = mock_client

        result = agent.run("Spec")
        assert not result.success
        assert result.iterations == 3
        assert "still broken" in result.summary

    def test_review_runs_only_after_completion_check_passes(self, work_dir: Path):
        """A failing deterministic check short-circuits the paid review call."""
        (work_dir / "m.py").write_text("x = 1\n")
        review = SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="tool_use",
                    name="submit_review",
                    input={
                        "findings": [
                            {
                                "severity": "blocking",
                                "file": "m.py",
                                "line": 1,
                                "title": "x is wrong",
                                "trace": "x should be 2",
                                "confidence": "high",
                            }
                        ]
                    },
                )
            ]
        )
        followup = SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="tool_use",
                    name="submit_review",
                    input={"findings": [], "previous": [{"id": 1, "status": "fixed"}]},
                )
            ]
        )
        checks = iter(["not yet", None, None])
        # The scripted client fails if calls arrive in any other order, so a review
        # call after the failed check would break the sequence.
        mock_client = _scripted_client(
            _make_response(_make_tool_use_block("t1", "done", {"summary": "a"})),
            _make_response(_make_tool_use_block("t2", "done", {"summary": "b"})),
            review,
            _make_response(
                _make_tool_use_block("t3", "write_file", {"path": "m.py", "content": "x = 2\n"}),
                _make_tool_use_block("t4", "done", {"summary": "c"}),
            ),
            followup,
        )
        config = AgentConfig(completion_check=lambda _: next(checks), review="always")
        agent = Agent.create(work_dir=work_dir, config=config)
        agent.client = mock_client

        result = agent.run("Spec")

        assert result.success
        assert result.summary == "c"
        assert len(mock_client.sent) == 5
        rejected = mock_client.sent[3][-1]["content"][0]["content"]
        assert "x is wrong" in rejected
        assert len(result.review_rounds) == 2

    def test_crashing_check_accepts_done(self, work_dir: Path):
        def check(_: Path) -> str | None:
            raise RuntimeError("boom")

        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_response(
            _make_tool_use_block("t1", "done", {"summary": "ok"}),
        )
        agent = Agent.create(work_dir=work_dir, config=AgentConfig(completion_check=check))
        agent.client = mock_client

        result = agent.run("Spec")
        assert result.success


class TestStallStop:
    def test_uncapped_run_stops_after_failures_without_a_file_change(self, work_dir: Path):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_response(
            _make_tool_use_block("t1", "read_file", {"path": "missing.py"}),
        )
        config = AgentConfig(max_failures_without_progress=4, review="off")
        agent = Agent.create(work_dir=work_dir, config=config)
        agent.client = mock_client

        result = agent.run("Spec")

        assert not result.success
        assert result.iterations == 4
        assert "Stalled" in result.summary
        # The warning lands at half the limit, before the stop.
        warned = [
            block
            for m in result.messages
            if m["role"] == "user" and isinstance(m["content"], list)
            for block in m["content"]
            if block.get("type") == "text" and "failures without a file change" in block["text"]
        ]
        assert len(warned) == 3

    def test_file_change_resets_the_failure_count(self, work_dir: Path):
        fail = _make_response(_make_tool_use_block("t", "read_file", {"path": "missing.py"}))
        write = _make_response(
            _make_tool_use_block("w", "write_file", {"path": "a.py", "content": "a = 1\n"})
        )
        mock_client = _scripted_client(
            fail, fail, write, fail, fail,
            _make_response(_make_tool_use_block("d", "done", {"summary": "ok"})),
        )
        config = AgentConfig(max_failures_without_progress=3, review="off")
        agent = Agent.create(work_dir=work_dir, config=config)
        agent.client = mock_client

        result = agent.run("Spec")

        assert result.success
        assert result.iterations == 6

    def test_explicit_cap_disables_the_stall_stop(self, work_dir: Path):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_response(
            _make_tool_use_block("t1", "read_file", {"path": "missing.py"}),
        )
        config = AgentConfig(max_iterations=6, max_failures_without_progress=2, review="off")
        agent = Agent.create(work_dir=work_dir, config=config)
        agent.client = mock_client

        result = agent.run("Spec")

        assert result.iterations == 6
        assert "maximum iterations" in result.summary.lower()


class TestAgentConfig:
    @pytest.mark.parametrize(
        ("max_iterations", "review", "cap"),
        [(None, "off", None), (None, "auto", None), (None, "always", None), (0, "auto", None), (7, "off", 7)],
    )
    def test_iteration_cap_ignores_review_mode(self, max_iterations, review, cap):
        assert AgentConfig(max_iterations=max_iterations, review=review).iteration_cap() == cap

    def test_defaults(self):
        config = AgentConfig()
        assert config.max_tokens == 16384
        assert "claude" in config.model.lower() or "sonnet" in config.model.lower()

    def test_create_passes_retry_budget_to_client(self, work_dir: Path):
        agent = Agent.create(work_dir=work_dir, config=AgentConfig(api_max_retries=7))
        assert agent.client.max_retries == 7

    def test_custom_values(self):
        config = AgentConfig(model="test-model", max_iterations=5, max_tokens=1024)
        assert config.model == "test-model"
        assert config.max_iterations == 5
        assert config.max_tokens == 1024

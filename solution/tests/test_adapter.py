"""Tests for the SWE-bench adapter's run bookkeeping."""

from __future__ import annotations

import json
from pathlib import Path

from anthropic.types import TextBlock, ToolUseBlock

from evaluation.adapter import write_transcript
from spec_agent.agent import AgentResult


def test_write_transcript_serializes_sdk_content_blocks(tmp_path: Path):
    """Assistant turns hold SDK pydantic blocks, which json.dumps rejects on its own."""
    messages = [
        {"role": "user", "content": "Resolve the issue"},
        {
            "role": "assistant",
            "content": [
                TextBlock(type="text", text="Looking"),
                ToolUseBlock(type="tool_use", id="t1", name="read_file", input={"path": "a.py"}),
            ],
        },
    ]
    result = AgentResult(success=False, summary="", iterations=1, tool_calls=0, messages=messages)
    path = tmp_path / "transcripts" / "x.json"

    write_transcript(path, result)

    saved = json.loads(path.read_text())
    assert saved[1]["content"][1]["input"] == {"path": "a.py"}

"""Tests for the SWE-bench adapter's run bookkeeping."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from anthropic.types import TextBlock, ToolUseBlock

from evaluation.adapter import (
    prepare_repo,
    remove_stray_files,
    swe_bench_check,
    write_transcript,
)
from evaluation.patch import collect_patch
from spec_agent.agent import AgentResult


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo, check=True, capture_output=True,
    )


def test_patch_keeps_the_fix_and_drops_scratch_files(tmp_path: Path):
    """The astropy-12907 shape: right fix, plus a root-level test_fix.py, and no `done`."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    prepare_repo(repo)

    (repo / "pkg" / "mod.py").write_text("x = 2\n")
    (repo / "test_fix.py").write_text("assert True\n")
    (repo / ".agent_scratch" / "repro.py").write_text("print(1)\n")

    # done is held back by the root-level file only; the scratch dir is ignored.
    rejection = swe_bench_check(repo)
    assert "test_fix.py" in rejection
    assert ".agent_scratch" not in rejection

    remove_stray_files(repo)
    patch = collect_patch(repo)

    assert swe_bench_check(repo) is None
    assert "+x = 2" in patch
    assert "test_fix.py" not in patch
    assert "repro.py" not in patch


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

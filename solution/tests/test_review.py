"""Tests for the optional review step, using a scripted reviewer client."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from spec_agent.review import ReviewCheck, collect_changes


def _review(findings: list[dict[str, Any]], previous: list[dict[str, Any]] | None = None):
    payload: dict[str, Any] = {"findings": findings}
    if previous is not None:
        payload["previous"] = previous
    block = SimpleNamespace(type="tool_use", name="submit_review", input=payload)
    return SimpleNamespace(content=[block])


def _finding(severity: str = "blocking", confidence: str = "high", line: int = 2) -> dict[str, Any]:
    return {
        "severity": severity,
        "file": "m.py",
        "line": line,
        "title": "wrong result",
        "trace": "f(0) returns 1",
        "confidence": confidence,
    }


def _client(*responses: SimpleNamespace) -> MagicMock:
    client = MagicMock()
    client.messages.create.side_effect = list(responses)
    return client


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    d = tmp_path / "repo"
    d.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    (d / "m.py").write_text("def f(x):\n    return x\n")
    (d / ".gitignore").write_text("ignored.txt\n")
    subprocess.run(["git", "add", "."], cwd=d, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        cwd=d,
        check=True,
    )
    return d


class TestCollectChanges:
    def test_git_repo_reports_modified_and_untracked_but_not_ignored(self, repo: Path):
        (repo / "m.py").write_text("def f(x):\n    return x + 1\n")
        (repo / "new.py").write_text("y = 2\n")
        (repo / "ignored.txt").write_text("skip me\n")
        changes = collect_changes(repo)
        assert changes == {
            "m.py": ("def f(x):\n    return x\n", "def f(x):\n    return x + 1\n"),
            "new.py": ("", "y = 2\n"),
        }

    def test_directory_nested_in_another_repo_is_reviewed_on_its_own(self, repo: Path):
        # Agent output under a project checkout must not be diffed against that project.
        (repo / "m.py").write_text("def f(x):\n    return 0\n")
        out = repo / "output" / "pkg"
        out.mkdir(parents=True)
        (out / "a.py").write_text("a = 1\n")
        assert collect_changes(out) == {"a.py": ("", "a = 1\n")}

    def test_non_utf8_tracked_file_does_not_crash(self, repo: Path):
        (repo / "latin.txt").write_bytes(b"caf\xe9\n")
        subprocess.run(["git", "add", "latin.txt"], cwd=repo, check=True)
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "latin"],
            cwd=repo,
            check=True,
        )
        (repo / "latin.txt").write_bytes(b"caf\xe9!\n")
        assert set(collect_changes(repo)) == {"latin.txt"}

    def test_plain_directory_treats_files_as_added_and_skips_env_dirs(self, tmp_path: Path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "a.py").write_text("a = 1\n")
        (tmp_path / ".venv").mkdir()
        (tmp_path / ".venv" / "x.py").write_text("noise\n")
        assert collect_changes(tmp_path) == {"pkg/a.py": ("", "a = 1\n")}


class TestReviewCheck:
    @pytest.mark.parametrize(
        ("finding", "bounces"),
        [
            (_finding("blocking", "high"), True),
            (_finding("significant", "medium"), True),
            (_finding("significant", "low"), False),
            (_finding("should_fix", "high"), False),
            (_finding("nit", "high"), False),
        ],
        ids=["blocking", "significant", "low_confidence", "should_fix", "nit"],
    )
    def test_only_confident_serious_findings_bounce(self, repo: Path, finding, bounces):
        (repo / "m.py").write_text("def f(x):\n    return 1\n")
        check = ReviewCheck(client=_client(_review([finding])), model="m", task="t")
        message = check(repo, "summary")
        assert (message is not None) == bounces
        if bounces:
            assert "m.py:2" in message
            assert "f(0) returns 1" in message

    def test_request_carries_task_summary_diff_and_numbered_file(self, repo: Path):
        (repo / "m.py").write_text("def f(x):\n    return 1\n")
        client = _client(_review([]))
        ReviewCheck(client=client, model="m", task="fix f")(repo, "changed f")
        content = client.messages.create.call_args.kwargs["messages"][0]["content"]
        assert "<task>\nfix f\n</task>" in content
        assert "changed f" in content
        assert "-    return x\n+    return 1" in content
        assert "     2\t    return 1" in content

    def test_unchanged_tree_reuses_verdict_without_a_call(self, repo: Path):
        (repo / "m.py").write_text("def f(x):\n    return 1\n")
        client = _client(_review([_finding()]))
        check = ReviewCheck(client=client, model="m", task="t")
        first = check(repo, "s")
        assert check(repo, "s again") == first
        assert client.messages.create.call_count == 1

    def test_followup_settles_previous_findings(self, repo: Path):
        (repo / "m.py").write_text("def f(x):\n    return 1\n")
        client = _client(
            _review([_finding()]),
            _review([], previous=[{"id": 1, "status": "fixed"}]),
        )
        check = ReviewCheck(client=client, model="m", task="t")
        assert check(repo, "s") is not None

        (repo / "m.py").write_text("def f(x):\n    return x\n\n# done\n")
        assert check(repo, "fixed it") is None

        second = client.messages.create.call_args_list[1].kwargs
        assert "follow-up review" in second["system"]
        assert '"id": 1' in second["messages"][0]["content"]
        assert "+# done" in second["messages"][0]["content"]

    def test_followup_keeps_unsettled_finding_open(self, repo: Path):
        (repo / "m.py").write_text("def f(x):\n    return 1\n")
        client = _client(_review([_finding()]), _review([], previous=[]))
        check = ReviewCheck(client=client, model="m", task="t")
        check(repo, "s")
        (repo / "m.py").write_text("def f(x):\n    return 2\n")
        assert "m.py:2" in check(repo, "s")

    def test_round_cap_accepts_without_calling(self, repo: Path):
        client = _client(_review([_finding()]))
        check = ReviewCheck(client=client, model="m", task="t", max_rounds=1)
        (repo / "m.py").write_text("def f(x):\n    return 1\n")
        assert check(repo, "s") is not None
        (repo / "m.py").write_text("def f(x):\n    return 2\n")
        assert check(repo, "s") is None
        assert client.messages.create.call_count == 1

    @pytest.mark.parametrize(
        ("files", "lines_each", "reviewed"),
        [(1, 99, False), (1, 100, True), (4, 1, False), (5, 1, True)],
        ids=["99_lines", "100_lines", "4_files", "5_files"],
    )
    def test_auto_mode_reviews_only_large_changes(
        self, repo: Path, files: int, lines_each: int, reviewed: bool
    ):
        for i in range(files):
            (repo / f"new{i}.py").write_text("".join(f"v{n} = {n}\n" for n in range(lines_each)))
        client = _client(_review([]))
        check = ReviewCheck(client=client, model="m", task="t", only_if_large=True)
        check(repo, "s")
        assert client.messages.create.call_count == (1 if reviewed else 0)

    def test_auto_mode_followup_runs_after_change_shrinks(self, repo: Path):
        (repo / "big.py").write_text("".join(f"v{n} = {n}\n" for n in range(150)))
        client = _client(_review([_finding()]), _review([], previous=[{"id": 1, "status": "fixed"}]))
        check = ReviewCheck(client=client, model="m", task="t", only_if_large=True)
        assert check(repo, "s") is not None
        (repo / "big.py").unlink()
        (repo / "m.py").write_text("def f(x):\n    return 2\n")
        assert check(repo, "s") is None
        assert client.messages.create.call_count == 2

    def test_no_changes_skips_review(self, repo: Path):
        client = _client()
        assert ReviewCheck(client=client, model="m", task="t")(repo, "s") is None
        client.messages.create.assert_not_called()

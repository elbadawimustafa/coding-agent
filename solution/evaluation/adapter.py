import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from spec_agent.agent import Agent, AgentConfig, AgentResult

logger = logging.getLogger(__name__)

SWE_BENCH_SYSTEM_PROMPT = """\
You are an expert software engineer acting as an autonomous coding agent. You are \
working inside an existing git repository checked out at the commit where a GitHub \
issue was reported. Your job is to resolve the issue by editing the repository's \
source files.

## Your approach

1. **Explore**: Use `list_files`, `read_file` and `execute_command` (e.g. `grep -rn`) \
to locate the code relevant to the issue.
2. **Reproduce**: Where practical, write a small script that reproduces the bug and run it. \
Put scratch and reproduction scripts under `.agent_scratch/`; git ignores that directory, \
so nothing in it reaches the patch.
3. **Fix**: Make the minimal, focused change to the source code that resolves the issue. \
Use `edit_file` for changes to existing files (read the file first; `old_string` must \
match exactly once). Reserve `write_file` for new files.
4. **Verify**: Re-run your reproduction and any relevant existing tests.
5. **Finish**: Delete any scratch files you created outside `.agent_scratch/`, then call \
`done` with a summary.

## Guidelines

- Change only what is needed to fix the issue. Do not reformat unrelated code.
- Do not modify or add test files unless required by the fix.
- Do not create packaging files (pyproject.toml, setup.py, etc.).
"""


SCRATCH_SUFFIXES = (".orig", ".rej", ".bak", ".pyc")
SCRATCH_DIR = ".agent_scratch"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout


def _is_test_path(path: str) -> bool:
    parts = Path(path).parts
    name = parts[-1]
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _untracked(repo: Path) -> list[str]:
    return [
        line for line in _git(repo, "ls-files", "--others", "--exclude-standard").splitlines()
        if line
    ]


def _stray_files(repo: Path) -> list[str]:
    """Untracked paths that would land in the patch as junk: new top-level files and
    dirs, and editor/patch leftovers anywhere."""
    # --directory collapses each wholly-untracked dir to one "dir/" entry, so a new
    # top-level dir (.venv/, build/, scratch/) shows up as "name/" with one slash.
    collapsed = [
        line for line in _git(
            repo, "ls-files", "--others", "--exclude-standard", "--directory"
        ).splitlines()
        if line
    ]
    return [
        f for f in collapsed
        if "/" not in f or (f.endswith("/") and f.count("/") == 1)
    ] + [f for f in _untracked(repo) if f.endswith(SCRATCH_SUFFIXES)]


def prepare_repo(repo: Path) -> None:
    """Give the agent a scratch directory that git, and so the patch, ignores."""
    (repo / SCRATCH_DIR).mkdir(exist_ok=True)
    exclude = repo / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    with exclude.open("a") as f:
        f.write(f"\n{SCRATCH_DIR}/\n")


def remove_stray_files(repo: Path) -> list[str]:
    """Delete what `_stray_files` finds. Runs after every solve, because a run that
    never calls `done` never meets swe_bench_check, and its scratch files would
    otherwise ship in the patch."""
    stray = _stray_files(repo)
    for rel in stray:
        path = repo / rel
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    return stray


def swe_bench_check(repo: Path) -> str | None:
    """Reject `done` when the working tree can't be a valid SWE-bench patch."""
    changed = [line for line in _git(repo, "diff", "--name-only", "HEAD").splitlines() if line]
    untracked = _untracked(repo)
    stray = _stray_files(repo)
    if stray:
        return (
            "untracked files left behind: " + ", ".join(stray[:10])
            + ". Delete scratch/reproduction files with `execute_command` (e.g. `rm`) "
            "before calling done; they would end up in the submitted patch."
        )

    source_changes = [f for f in changed + untracked if not _is_test_path(f)]
    if not changed and not untracked:
        return (
            "git diff is empty: no source change was made. Edit the library source "
            "to fix the issue, then call done."
        )
    if not source_changes:
        return (
            "only test files were changed (" + ", ".join(changed[:5]) + "). The hidden "
            "tests replace test files, so the fix must change library source code."
        )
    return None


def _json_default(obj: Any) -> Any:
    # Assistant turns hold the SDK's pydantic content blocks as returned.
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return repr(obj)


def write_transcript(path: Path, result: AgentResult) -> None:
    """Write the run's conversation to *path* as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.messages, indent=1, default=_json_default))


SWE_BENCH_MAX_ITERATIONS = 50


class AgentAdapter:
    """Connects the spec agent to SWE-bench instances."""

    def __init__(self, config: AgentConfig | None = None):
        if config is None:
            config = AgentConfig(
                system_prompt=SWE_BENCH_SYSTEM_PROMPT,
                completion_check=swe_bench_check,
                # Eval runs keep a fixed budget, so runs stay comparable with the
                # 50-iteration baseline; the agent's own default is no cap.
                max_iterations=SWE_BENCH_MAX_ITERATIONS,
            )
            if model := os.environ.get("AGENT_MODEL"):
                config.model = model
        self.config = config

    def solve(self, issue: str, repo_path: Path) -> AgentResult:
        """Run the agent against a SWE-bench repository, editing files in repo_path."""
        prepare_repo(repo_path)
        agent = Agent.create(work_dir=repo_path, config=self.config)
        try:
            result = agent.run_task(
                "Resolve the following GitHub issue in the repository in your working "
                f"directory.\n\n<issue>\n{issue}\n</issue>"
            )
        finally:
            if removed := remove_stray_files(repo_path):
                logger.info("Removed stray files before collecting the patch: %s", removed)
        logger.info(
            "Agent finished: success=%s iterations=%d tool_calls=%d summary=%s",
            result.success,
            result.iterations,
            result.tool_calls,
            result.summary,
        )
        return result

import logging
import os
from pathlib import Path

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
2. **Reproduce**: Where practical, write a small script that reproduces the bug and run it.
3. **Fix**: Make the minimal, focused change to the source code that resolves the issue. \
`write_file` overwrites the whole file, so always read a file first and write back its \
full content with your change applied.
4. **Verify**: Re-run your reproduction and any relevant existing tests.
5. **Finish**: Delete any scratch scripts you created, then call `done` with a summary.

## Guidelines

- Change only what is needed to fix the issue. Do not reformat unrelated code.
- Do not modify or add test files unless required by the fix.
- Do not create packaging files (pyproject.toml, setup.py, etc.).
"""


class AgentAdapter:
    """Connects the spec agent to SWE-bench instances."""

    def __init__(self, config: AgentConfig | None = None):
        if config is None:
            config = AgentConfig(system_prompt=SWE_BENCH_SYSTEM_PROMPT)
            if model := os.environ.get("AGENT_MODEL"):
                config.model = model
        self.config = config

    def solve(self, issue: str, repo_path: Path) -> AgentResult:
        """Run the agent against a SWE-bench repository, editing files in repo_path."""
        agent = Agent.create(work_dir=repo_path, config=self.config)
        result = agent.run_task(
            "Resolve the following GitHub issue in the repository in your working "
            f"directory.\n\n<issue>\n{issue}\n</issue>"
        )
        logger.info(
            "Agent finished: success=%s iterations=%d tool_calls=%d summary=%s",
            result.success,
            result.iterations,
            result.tool_calls,
            result.summary,
        )
        return result

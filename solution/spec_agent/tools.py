"""Tool definitions and execution for the coding agent.

Tools are the agent's interface to the environment. Each tool is defined as an
Anthropic tool schema and has a corresponding execution function. We keep the
tool set intentionally small and general-purpose:

- write_file: Create or overwrite files in the working directory
- edit_file: Replace an exact, unique substring in an existing file
- read_file: Read file contents with line numbers, paginated by offset/limit
- list_files: Explore directory structure
- execute_command: Run shell commands (build, test, install) inside the sandbox
- done: Signal that the task is complete

This minimal set covers the full "write code → run it → read output → iterate"
loop without giving the agent unnecessary capabilities.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Maximum output length from command execution to avoid flooding context
MAX_COMMAND_OUTPUT = 10_000
# How much of a truncated output's start to keep; the rest of the budget goes to
# its end, where test runners and tracebacks put the part that matters.
TRUNCATION_HEAD_CHARS = 3_000
# Command timeout in seconds
COMMAND_TIMEOUT = 60
# read_file pagination: default page length and a hard cap on characters per page
READ_DEFAULT_LIMIT = 2_000
READ_MAX_CHARS = 40_000

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "write_file",
        "description": (
            "Create or overwrite a file at the given path relative to the working directory. "
            "Creates parent directories automatically. Use this for new files or complete "
            "rewrites; to change part of an existing file, use `edit_file` instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path within the working directory (e.g. 'src/main.py')",
                },
                "content": {
                    "type": "string",
                    "description": "The full file content to write",
                },
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Edit an existing file by replacing an exact substring. `old_string` must occur "
            "exactly once in the file (include surrounding lines to make it unique), or set "
            "`replace_all` to replace every occurrence. Whitespace and indentation must match "
            "exactly; do not include the line-number prefixes shown by `read_file`. The file "
            "must have been read with `read_file` (or written with `write_file`) first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path within the working directory",
                },
                "old_string": {
                    "type": "string",
                    "description": "The exact text to replace",
                },
                "new_string": {
                    "type": "string",
                    "description": "The replacement text",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace every occurrence instead of requiring a unique match",
                    "default": False,
                },
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read a file at the given path relative to the working directory. Output is "
            "prefixed with line numbers (`<n>\\t<line>`). Returns up to "
            f"{READ_DEFAULT_LIMIT} lines per call; use `offset` and `limit` to page through "
            "large files, or `grep -n` via `execute_command` to find the lines you need."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path within the working directory",
                },
                "offset": {
                    "type": "integer",
                    "description": "1-based line number to start from (default 1)",
                    "minimum": 1,
                },
                "limit": {
                    "type": "integer",
                    "description": f"Maximum number of lines to return (default {READ_DEFAULT_LIMIT})",
                    "minimum": 1,
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_files",
        "description": (
            "List files and directories at a path relative to the working directory. "
            "Returns a recursive listing up to 3 levels deep. Use this to understand "
            "project structure or verify that files were created."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to list (defaults to '.' for the root)",
                    "default": ".",
                },
            },
            "required": [],
        },
    },
    {
        "name": "execute_command",
        "description": (
            "Execute a shell command in the working directory. Use this to run builds, "
            "tests, install dependencies, or verify that the project works. Commands run "
            f"with a {COMMAND_TIMEOUT}s timeout. Output over {MAX_COMMAND_OUTPUT} chars keeps "
            "its beginning and end and drops the middle."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute (e.g. 'python -m pytest')",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "done",
        "description": (
            "Signal that the task is complete. Call this when the specification has been "
            "fully implemented, tests pass, and the package is ready. Include a brief "
            "summary of what was created."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Brief summary of the completed work",
                },
            },
            "required": ["summary"],
        },
    },
]


@dataclass
class ToolResult:
    """Result of executing a tool."""

    output: str
    is_error: bool = False


class ToolExecutor:
    """Executes tools within a sandboxed working directory.

    All file operations are restricted to the working directory to prevent
    the agent from modifying files outside its designated workspace.
    """

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        # Files the agent has seen or written; edit_file refuses any other file so
        # the model edits text it has actually looked at.
        self._viewed: set[Path] = set()

    def execute(self, tool_name: str, tool_input: dict[str, Any]) -> ToolResult:
        """Dispatch a tool call to the appropriate handler."""
        handlers = {
            "write_file": self._write_file,
            "edit_file": self._edit_file,
            "read_file": self._read_file,
            "list_files": self._list_files,
            "execute_command": self._execute_command,
            "done": self._done,
        }

        handler = handlers.get(tool_name)
        if handler is None:
            return ToolResult(output=f"Unknown tool: {tool_name}", is_error=True)

        try:
            return handler(tool_input)
        except Exception as e:
            return ToolResult(output=f"Tool error: {type(e).__name__}: {e}", is_error=True)

    def _resolve_path(self, relative_path: str) -> Path:
        """Resolve a relative path and verify it stays within the working directory."""
        resolved = (self.work_dir / relative_path).resolve()
        # is_relative_to, unlike a string prefix check, rejects siblings such as
        # /work-other when the working directory is /work.
        if not resolved.is_relative_to(self.work_dir):
            raise ValueError(
                f"Path '{relative_path}' resolves outside the working directory"
            )
        return resolved

    def _write_file(self, inputs: dict[str, Any]) -> ToolResult:
        path = self._resolve_path(inputs["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inputs["content"], encoding="utf-8")
        self._viewed.add(path)
        return ToolResult(output=f"Written {len(inputs['content'])} bytes to {inputs['path']}")

    def _edit_file(self, inputs: dict[str, Any]) -> ToolResult:
        rel = inputs["path"]
        path = self._resolve_path(rel)
        old, new = inputs["old_string"], inputs["new_string"]
        replace_all = bool(inputs.get("replace_all", False))

        if not path.is_file():
            return ToolResult(output=f"File not found: {rel}", is_error=True)
        if path not in self._viewed:
            return ToolResult(
                output=f"Read the file first: call read_file(path='{rel}') before editing it.",
                is_error=True,
            )
        if not old:
            return ToolResult(
                output="old_string is empty; use write_file to create or rewrite a file.",
                is_error=True,
            )
        if old == new:
            return ToolResult(output="No-op: old_string and new_string are identical.", is_error=True)

        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        if count == 0:
            return ToolResult(
                output=(
                    f"old_string not found in {rel}. Re-read the relevant lines with read_file "
                    "and copy the text exactly, without the line-number prefixes."
                ),
                is_error=True,
            )
        if count > 1 and not replace_all:
            return ToolResult(
                output=(
                    f"old_string matches {count} times in {rel}. Include more surrounding "
                    "lines to make it unique, or set replace_all=true."
                ),
                is_error=True,
            )

        path.write_text(text.replace(old, new), encoding="utf-8")
        start_line = text[: text.index(old)].count("\n") + 1
        noun = "occurrence" if count == 1 else "occurrences"
        return ToolResult(output=f"Replaced {count} {noun} in {rel} (first at line {start_line}).")

    def _read_file(self, inputs: dict[str, Any]) -> ToolResult:
        rel = inputs["path"]
        path = self._resolve_path(rel)
        if not path.is_file():
            return ToolResult(output=f"File not found: {rel}", is_error=True)

        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        self._viewed.add(path)
        total = len(lines)
        if total == 0:
            return ToolResult(output="(empty file)")

        offset = max(1, int(inputs.get("offset") or 1))
        limit = max(1, int(inputs.get("limit") or READ_DEFAULT_LIMIT))
        if offset > total:
            return ToolResult(
                output=f"offset {offset} is past the end of {rel} ({total} lines).",
                is_error=True,
            )

        out: list[str] = []
        size = 0
        last = offset - 1
        for n in range(offset, min(total, offset + limit - 1) + 1):
            line = f"{n:>6}\t{lines[n - 1]}"
            if out and size + len(line) + 1 > READ_MAX_CHARS:
                break
            out.append(line)
            size += len(line) + 1
            last = n

        if last < total:
            out.append(
                f"[showing lines {offset}-{last} of {total}; "
                f"call read_file with offset={last + 1} to continue]"
            )
        return ToolResult(output="\n".join(out))

    def _list_files(self, inputs: dict[str, Any]) -> ToolResult:
        rel_path = inputs.get("path", ".")
        path = self._resolve_path(rel_path)
        if not path.is_dir():
            return ToolResult(output=f"Not a directory: {rel_path}", is_error=True)

        lines: list[str] = []
        for root, dirs, files in os.walk(path):
            depth = str(Path(root).resolve()).replace(str(path.resolve()), "").count(os.sep)
            if depth >= 3:
                dirs.clear()
                continue
            indent = "  " * depth
            dir_name = Path(root).name if depth > 0 else rel_path
            lines.append(f"{indent}{dir_name}/")
            for f in sorted(files):
                lines.append(f"{indent}  {f}")
            dirs[:] = sorted(dirs)

        return ToolResult(output="\n".join(lines) if lines else "(empty directory)")

    def _execute_command(self, inputs: dict[str, Any]) -> ToolResult:
        command = inputs["command"]

        # Block commands that could escape the working directory
        dangerous_patterns = ["rm -rf /", "rm -rf ~", "sudo ", "mkfs", "dd if="]
        for pattern in dangerous_patterns:
            if pattern in command:
                return ToolResult(
                    output=f"Blocked potentially dangerous command containing '{pattern}'",
                    is_error=True,
                )

        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.work_dir,
                capture_output=True,
                text=True,
                timeout=COMMAND_TIMEOUT,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                output=f"Command timed out after {COMMAND_TIMEOUT}s: {command}",
                is_error=True,
            )

        output_parts: list[str] = []
        if result.stdout:
            output_parts.append(result.stdout)
        if result.stderr:
            output_parts.append(f"[stderr]\n{result.stderr}")

        output = truncate_middle("\n".join(output_parts) or "(no output)", MAX_COMMAND_OUTPUT)

        if result.returncode != 0:
            output = f"[exit code {result.returncode}]\n{output}"
            return ToolResult(output=output, is_error=True)

        return ToolResult(output=output)

    def _done(self, inputs: dict[str, Any]) -> ToolResult:
        return ToolResult(output=inputs.get("summary", "Done"))


def truncate_middle(text: str, limit: int, head: int = TRUNCATION_HEAD_CHARS) -> str:
    """Shorten *text* to about *limit* chars, keeping its start and its end."""
    if len(text) <= limit:
        return text
    head = min(head, limit)
    tail = limit - head
    omitted = len(text) - head - tail
    marker = f"\n... [{omitted} chars omitted from the middle of {len(text)} total] ...\n"
    return text[:head] + marker + (text[-tail:] if tail else "")

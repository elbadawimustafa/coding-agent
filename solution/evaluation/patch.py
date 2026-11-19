import subprocess
from pathlib import Path


def collect_patch(repo_path: Path) -> str:
    # Include untracked files in the diff.
    subprocess.run(
        ["git", "add", "-N", "."],
        cwd=repo_path,
        check=True,
        capture_output=True,
    )

    result = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=repo_path,
        check=True,
        capture_output=True,
        text=True,
    )

    return result.stdout
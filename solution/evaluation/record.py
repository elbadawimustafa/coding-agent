"""Archive a finished SWE-bench run and regenerate the results site.

Each run is stored under results/runs/<run_id>/ (predictions, agent stats,
harness report) and summarised as one line in results/history.jsonl. The
static site in <repo>/docs/ is rebuilt from the history so GitHub Pages can
serve it.
"""

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from evaluation.site import build_site

SOLUTION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SOLUTION_DIR.parent
RESULTS_DIR = SOLUTION_DIR / "results"
HISTORY = RESULTS_DIR / "history.jsonl"
DOCS_DIR = REPO_ROOT / "docs"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _status(instance_id: str, report: dict) -> str:
    for key, status in [
        ("resolved_ids", "resolved"),
        ("unresolved_ids", "unresolved"),
        ("empty_patch_ids", "empty_patch"),
        ("error_ids", "error"),
    ]:
        if instance_id in report.get(key, []):
            return status
    return "incomplete"


def record(args) -> dict:
    report_path = Path(args.report)
    report = json.loads(report_path.read_text())
    predictions_path = Path(args.predictions)
    stats_path = predictions_path.with_name("agent_stats.jsonl")
    stats = {s["instance_id"]: s for s in _read_jsonl(stats_path)}

    run_dir = RESULTS_DIR / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(report_path, run_dir / "report.json")
    shutil.copy(predictions_path, run_dir / "predictions.jsonl")
    if stats_path.exists():
        shutil.copy(stats_path, run_dir / "agent_stats.jsonl")

    instances = []
    for pred in _read_jsonl(predictions_path):
        iid = pred["instance_id"]
        stat = stats.get(iid, {})
        instances.append({
            "instance_id": iid,
            "status": _status(iid, report),
            **{k: stat.get(k) for k in
               ("iterations", "tool_calls", "duration_s", "patch_lines", "error")},
        })

    submitted = report.get("submitted_instances", len(instances))
    resolved = report.get("resolved_instances", 0)
    entry = {
        "run_id": args.run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "--short", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", "solution/spec_agent",
                           "solution/evaluation")),
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "notes": args.notes,
        "submitted": submitted,
        "resolved": resolved,
        "unresolved": report.get("unresolved_instances", 0),
        "empty_patch": report.get("empty_patch_instances", 0),
        "error": report.get("error_instances", 0),
        "resolve_rate": round(resolved / submitted, 4) if submitted else 0.0,
        "instances": instances,
    }

    history = [h for h in _read_jsonl(HISTORY) if h["run_id"] != args.run_id]
    history.append(entry)
    HISTORY.write_text("".join(json.dumps(h) + "\n" for h in history))

    build_site(history, DOCS_DIR)
    report_path.unlink()
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    entry = record(args)
    print(
        f"Recorded {entry['run_id']}: {entry['resolved']}/{entry['submitted']} "
        f"resolved ({entry['resolve_rate']:.0%}). Site: {DOCS_DIR / 'index.html'}"
    )


if __name__ == "__main__":
    main()

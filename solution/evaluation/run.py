import argparse
import json
import logging
import subprocess
import tempfile
import time

from pathlib import Path
from datasets import load_dataset

from evaluation.adapter import AgentAdapter, write_transcript
from evaluation.patch import collect_patch


def run_evaluation(args):
    dataset = load_dataset(
        args.dataset,
        split=args.split,
    )

    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    agent = AgentAdapter()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    transcripts_dir = output_path.with_name("transcripts")
    predictions = []
    stats = []

    for instance in dataset:
        instance_id = instance["instance_id"]

        print(f"\nEvaluating {instance_id}")

        with tempfile.TemporaryDirectory() as tmp:
            repo_path = Path(tmp) / "repo"

            subprocess.run(
                [
                    "git",
                    "clone",
                    f"https://github.com/{instance['repo']}.git",
                    str(repo_path),
                ],
                check=True,
            )

            subprocess.run(
                ["git", "checkout", instance["base_commit"]],
                cwd=repo_path,
                check=True,
            )

            stat = {"instance_id": instance_id, "repo": instance["repo"]}
            started = time.monotonic()
            try:
                result = agent.solve(
                    issue=instance["problem_statement"],
                    repo_path=repo_path,
                )
                stat.update(
                    success=result.success,
                    iterations=result.iterations,
                    tool_calls=result.tool_calls,
                    summary=result.summary,
                )
                write_transcript(transcripts_dir / f"{instance_id}.json", result)
            except Exception as e:
                logging.exception("Agent failed on %s", instance_id)
                stat.update(success=False, error=f"{type(e).__name__}: {e}")
            stat["duration_s"] = round(time.monotonic() - started, 1)

            patch = collect_patch(repo_path)

            stat["patch_lines"] = patch.count("\n")
            stats.append(stat)

            predictions.append({
                "instance_id": instance_id,
                "model_name_or_path": args.model_name,
                "model_patch": patch,
            })

    with output_path.open("w") as f:
        for prediction in predictions:
            f.write(json.dumps(prediction) + "\n")

    stats_path = output_path.with_name("agent_stats.jsonl")
    with stats_path.open("w") as f:
        for stat in stats:
            f.write(json.dumps(stat) + "\n")

    print(f"\nPredictions saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="SWE-bench/SWE-bench_Lite",
    )

    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=1)

    parser.add_argument(
        "--output",
        default="results/predictions/predictions.jsonl",
    )

    parser.add_argument(
        "--model-name",
        default="spec-agent",
    )

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    run_evaluation(args)


if __name__ == "__main__":
    main()
import argparse
import json
import logging
import subprocess
import tempfile

from pathlib import Path
from datasets import load_dataset

from evaluation.adapter import AgentAdapter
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

    predictions = []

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

            try:
                agent.solve(
                    issue=instance["problem_statement"],
                    repo_path=repo_path,
                )
            except Exception:
                logging.exception("Agent failed on %s", instance_id)

            patch = collect_patch(repo_path)

            predictions.append({
                "instance_id": instance_id,
                "model_name_or_path": args.model_name,
                "model_patch": patch,
            })

    with output_path.open("w") as f:
        for prediction in predictions:
            f.write(json.dumps(prediction) + "\n")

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
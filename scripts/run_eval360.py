#!/usr/bin/env python3
"""Run the project's fixed arithmetic smoke set against a served checkpoint."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

TASK_NAME = "k2_arithmetic_smoke_v1"
CASES = (
    ("A box contains 18 blue marbles and 27 red marbles. How many marbles are in the box?", "45"),
    ("Mina buys 7 packs of 12 pencils and gives 19 pencils away. How many pencils remain?", "65"),
    ("A baker arranges 156 buns equally among 12 trays. How many buns are on each tray?", "13"),
    ("A tank holds 240 liters. It is filled to three quarters of its capacity. How many liters are in the tank?", "180"),
    ("A ticket originally costs 75 dollars and is discounted by 20 percent. What is the new price in dollars?", "60"),
    ("Ada has 24 cards, and Ben has twice as many. Ada receives 6 more cards. How many more cards does Ben now have than Ada?", "18"),
    ("A cyclist travels at 18 kilometers per hour for 2 and a half hours. How many kilometers does the cyclist travel?", "45"),
    ("A rectangle is 14 centimeters long and has a perimeter of 44 centimeters. What is its area in square centimeters?", "112"),
    ("An elevator starts at floor 6, moves down 9 floors, then up 5 floors. What numbered floor does it reach?", "2"),
    ("A jar weighs 31 grams when empty. With 16 identical bolts inside, it weighs 223 grams. How many grams does one bolt weigh?", "12"),
    ("A school orders 10 cartons, each containing 24 notebooks. After handing out 183 notebooks, how many notebooks remain?", "57"),
    ("Four whole numbers have an average of 17. Three of them are 9, 16, and 23. What is the fourth number?", "20"),
)


def write_frozen(path, content):
    """An output directory can resume identical inputs without reusing stale results."""
    try:
        with path.open("x", encoding="utf-8") as output:
            output.write(content)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Existing run input differs: {path}. Use a fresh output directory.")


def write_config(path, config):
    # A JSON object is valid YAML, which is the interface Eval360 expects.
    write_frozen(path, json.dumps(config, ensure_ascii=False, indent=2) + "\n")


def make_smoke_dataset(output, model_type):
    rows = []
    for index, (problem, target) in enumerate(CASES):
        question = problem + " Place the final number in \\boxed{}."
        rows.append({
            "row": index,
            "sample_id": f"arith-{index + 1:02d}",
            "completion_input": f"Question: {question}\nAnswer:",
            "chat_input": [{"role": "user", "content": question}],
            "ground_truth": target,
        })
    dataset_path = output / "dataset.jsonl"
    write_frozen(dataset_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    task_path = output / "task.yaml"
    write_config(task_path, {
        "uuid": TASK_NAME,
        "dataset_name": TASK_NAME,
        "semantic_version": "1.0.0",
        "mode": model_type,
        "data_path": str(dataset_path),
        "grader": {"type": "math-verify"},
        "average_over": [1],
        "pass_at": [1],
        "num_generations": len(rows),
    })
    return task_path, rows


def summarize_smoke(output, expected_rows):
    grade_paths = list((output / "results").rglob(f"{TASK_NAME}_grades.jsonl"))
    if len(grade_paths) != 1:
        raise SystemExit(f"Expected one grade file, found {len(grade_paths)}")
    grades = [json.loads(line) for line in grade_paths[0].read_text(encoding="utf-8").splitlines()]
    expected = {row["sample_id"] for row in expected_rows}
    graded_ids = [grade["sample_id"] for grade in grades]
    if len(graded_ids) != len(expected) or set(graded_ids) != expected:
        raise SystemExit("The evaluator did not grade every expected sample exactly once.")
    correct = sum(grade["correct"] == [True] for grade in grades)
    truncated = sum("length" in grade.get("finish_reasons", []) for grade in grades)
    correct_without_truncation = sum(
        grade["correct"] == [True] and "length" not in grade.get("finish_reasons", [])
        for grade in grades
    )
    summary = {
        "protocol": "local-arithmetic-smoke-v1",
        "samples": len(expected),
        "eval360_correct": correct,
        "eval360_accuracy": correct / len(expected),
        "truncated": truncated,
        "correct_excluding_truncations": correct_without_truncation,
        "grades_file": str(grade_paths[0].relative_to(output)),
    }
    write_config(output / "summary.json", summary)
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The exact served model ID from /v1/models.")
    parser.add_argument("--mode", choices=("base", "chat"), required=True)
    parser.add_argument("--checkpoint", required=True, help="A checkpoint SHA or immutable run artifact ID.")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval360", default="eval360", help="Path to the pinned Eval360 CLI.")
    parser.add_argument("--dataset-config", type=Path, help="Optional existing Eval360 task YAML with absolute data paths.")
    parser.add_argument("--max-tokens", type=int, help="Default 768 for smoke and 32768 for a supplied task.")
    parser.add_argument("--parallelism", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true", help="Write the frozen inputs without invoking Eval360.")
    args = parser.parse_args()

    if any(part in {"", ".", ".."} for part in args.model.split("/")):
        parser.error("Use a relative served model ID. For a local checkpoint, set SGLang --served-model-name.")
    output = args.output.resolve()
    model_type = "base" if args.mode == "base" else "instruct"
    smoke = args.dataset_config is None
    max_tokens = args.max_tokens if args.max_tokens is not None else (768 if smoke else 32768)
    if max_tokens < 1 or args.parallelism < 1:
        parser.error("--max-tokens and --parallelism must be positive")

    cli = shutil.which(args.eval360)
    if cli is None and not args.prepare_only:
        parser.error(f"Eval360 CLI was not found: {args.eval360}")

    output.mkdir(parents=True, exist_ok=True)
    if smoke:
        task_path, rows = make_smoke_dataset(output, model_type)
    else:
        task_path = args.dataset_config.resolve(strict=True)
    settings = {
        "temperature": 0.0 if smoke else 0.6,
        "top_p": 1.0 if smoke else 0.95,
        "max_tokens": max_tokens,
    }
    if args.mode == "chat":
        settings["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": "high"}}
    model_path = output / "model.yaml"
    write_config(model_path, {
        "external_model": {
            "base_name": args.model,
            "base_url": args.base_url,
            "api_key_env": "K2_EVAL360_API_KEY",
            "retry_policy": {
                "max_attempts": 2,
                "request_timeout_seconds": 120 if smoke else 1800,
                "total_deadline_seconds": 245 if smoke else 3605,
            },
        },
        "model_type": model_type,
        "parser_type": "noop",
        "max_simultaneous_requests": args.parallelism,
        "openai_kwargs": settings,
        "owner": "k2-horizon-lab",
        "ready": True,
        "output_path": str(output / "results"),
    })
    write_config(output / "protocol.json", {
        "protocol": "local-arithmetic-smoke-v1" if smoke else "custom-eval360-task",
        "checkpoint": args.checkpoint,
        "model_type": model_type,
        "task_config": str(task_path),
        "task_sha256": hashlib.sha256(task_path.read_bytes()).hexdigest(),
        "reference_eval360_revision": "30e14ec1d4127dcaf8e07317968c7aee3d313601",
    })
    if args.prepare_only:
        return

    env = os.environ.copy()
    # This pinned Eval360 revision logs its registered model fields. Use a dummy value.
    env["K2_EVAL360_API_KEY"] = "EMPTY"
    subprocess.run([
        str(Path(cli).absolute()), "--log-dir", str(output / "logs"), "evaluate-now", "--no-slurm",
        "--model-paths", str(model_path), "--data-paths", str(task_path),
    ], cwd=output, env=env, check=True)
    if smoke:
        summarize_smoke(output, rows)


if __name__ == "__main__":
    main()

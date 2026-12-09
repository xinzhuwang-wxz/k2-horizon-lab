#!/usr/bin/env python3
"""Rebuild the pinned public alternate AIME 2025 fixture for Eval360."""

import argparse
import hashlib
import json
import re
from pathlib import Path

SOURCE_SHA256 = {
    "I": "b91b3c96f05d9635d2a0692b124ebe023c1ff59cb19c074275e6c4b349d0659e",
    "II": "16a2dcfbbf9db1b11f8a69a3ba5e4cac73e3641b19a37e2307e9c12240bbed5e",
}
FIXTURE_SHA256 = "647474a9d5b201c2fc6abba95d1e16220eca19c51da33d0ad16cb55c0a94b63b"
ANSWER = re.compile(r"([0-9]{1,3})(?:\^\\circ)?")
SUFFIX = r" Show your work and put the final integer answer in \boxed{}."


def prepare(contest_i, contest_ii, output):
    rows = []
    for contest, path in (("I", contest_i), ("II", contest_ii)):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256[contest]:
            raise ValueError(f"Source file does not match pinned contest {contest}: {path}")
        questions = raw.splitlines()
        if len(questions) != 15:
            raise ValueError(f"Expected 15 questions in contest {contest}")
        for position, line in enumerate(questions, 1):
            item = json.loads(line)
            answer = ANSWER.fullmatch(item["answer"])
            if answer is None:
                raise ValueError(f"Unexpected answer format in contest {contest}, item {position}")
            rows.append({
                "row": len(rows), "sample_id": f"aime25-{contest}-{position:02d}",
                "chat_input": [{"role": "user", "content": item["question"] + SUFFIX}],
                "ground_truth": str(int(answer.group(1))),
            })
    fixture = "".join(json.dumps(row) + "\n" for row in rows).encode()
    if hashlib.sha256(fixture).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Prepared fixture differs from the audited 30-item fixture")
    output.mkdir(parents=True)
    dataset = output / "dataset.jsonl"
    dataset.write_bytes(fixture)
    task = {
        "uuid": "k2-aime-2025-opencompass-v1", "dataset_name": "aime-2025",
        "semantic_version": "1.0.0", "mode": "instruct", "data_path": str(dataset.resolve()),
        "grader": {"type": "math-verify"}, "average_over": [1], "pass_at": [1],
        "num_generations": len(rows),
    }
    (output / "task.yaml").write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contest_i", type=Path)
    parser.add_argument("contest_ii", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    prepare(args.contest_i, args.contest_ii, args.output)


if __name__ == "__main__":
    main()

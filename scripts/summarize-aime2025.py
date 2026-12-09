#!/usr/bin/env python3
"""Validate the frozen AIME 2025 run and emit a prompt-free result receipt."""

import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_NAME = "blackwell-official-aime-native-protocol.json"
PROTOCOL_PATH = ROOT / "docs" / "reading" / "evidence" / PROTOCOL_NAME
PASS_AT_ONE = re.compile(r'^"accuracy \(pass@1\)": ([0-9.eE+-]+)$', re.MULTILINE)


def read_samples(path):
    samples = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            sample_id = row["sample_id"]
            if sample_id in samples:
                raise ValueError(f"Duplicate sample ID {sample_id} in {path}")
            samples[sample_id] = row
    return samples


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def sample_receipt(fixture, generation, grade, output_limit):
    sample_id = fixture["sample_id"]
    if any(grade[key] != fixture[key] for key in ("row", "ground_truth", "chat_input")):
        raise ValueError(f"Graded input differs from the frozen fixture for {sample_id}")
    if any(grade[key] != generation[key] for key in (
        "generations", "generation_metadata", "finish_reasons", "response_usage",
    )):
        raise ValueError(f"Generation and grade files disagree for {sample_id}")

    [usage] = grade["response_usage"]
    [reason] = grade["finish_reasons"]
    [correct] = grade["correct"]
    if not isinstance(correct, bool) or reason not in {"stop", "length"}:
        raise ValueError(f"Invalid grade or finish reason for {sample_id}")
    completion_tokens = usage["completion_tokens"]
    reasoning_tokens = usage["reasoning_tokens"]
    if not 0 <= reasoning_tokens <= completion_tokens <= output_limit:
        raise ValueError(f"Invalid token accounting for {sample_id}")
    return {
        "id": sample_id,
        "finish_reason": reason,
        "correct": correct,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def summarize(fixture_file, result_directory):
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if sha256(fixture_file) != protocol["fixture"]["prepared_sha256"]:
        raise ValueError("Fixture bytes differ from the frozen alternate AIME 2025 protocol")
    fixture = read_samples(fixture_file)
    files = {
        key: result_directory / f"aime-2025_{key}.{suffix}"
        for key, suffix in (("generations", "jsonl"), ("grades", "jsonl"), ("scores", "yaml"))
    }
    generations = read_samples(files["generations"])
    grades = read_samples(files["grades"])
    size = protocol["fixture"]["samples"]
    if not (len(fixture) == size and fixture.keys() == generations.keys() == grades.keys()):
        raise ValueError(
            f"Need the same {size} IDs in the fixture, generations and grades. "
            f"Found {len(fixture)}, {len(generations)} and {len(grades)}."
        )

    output_limit = protocol["request"]["max_tokens"]
    rows = [
        sample_receipt(fixture[key], generations[key], grades[key], output_limit)
        for key in sorted(fixture)
    ]
    correct = sum(row["correct"] for row in rows)
    pass_at_one = correct / size
    scorer = PASS_AT_ONE.search(files["scores"].read_text(encoding="utf-8"))
    if scorer is None or abs(float(scorer.group(1)) - pass_at_one) > 1e-12:
        raise ValueError("Eval360 pass@1 and per-sample accuracy disagree")

    lengths = [row["completion_tokens"] for row in rows]
    return {
        "source_protocol": PROTOCOL_NAME,
        "published_model_card_aime_2025_percent": 41.7,
        "scope": "Public alternative protocol. Template and aggregation equivalence to IFM were not verified.",
        "expected": size,
        "graded": len(rows),
        "eval360_correct": correct,
        "eval360_pass_at_one": pass_at_one,
        "completed_and_correct": sum(row["correct"] and row["finish_reason"] == "stop" for row in rows),
        "finish_reasons": dict(Counter(row["finish_reason"] for row in rows)),
        "completion_tokens": {"min": min(lengths), "median": median(lengths), "max": max(lengths), "total": sum(lengths)},
        "result_file_sha256": {file.name: sha256(file) for file in files.values()},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.fixture, args.result_directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

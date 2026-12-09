#!/usr/bin/env python3
"""Audit exact and near overlap for the frozen xLLM splits and benchmark questions."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

WORD = re.compile(r"[^\W_]+", re.UNICODE)


def records(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def words(text):
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def shingles(tokens, width):
    return {" ".join(tokens[i:i + width]) for i in range(len(tokens) - width + 1)}


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validation_index(validation):
    postings = defaultdict(list)
    for row, document in enumerate(validation):
        if not document:
            continue
        # With Jaccard >= 4/5, at least ceil(4/5 * len(document)) shingles
        # must match. The longest possible nonmatching prefix is one shorter.
        needed = (4 * len(document) + 4) // 5
        prefix_size = len(document) - needed + 1
        for shingle in sorted(document)[:prefix_size]:
            postings[shingle].append(row)
    return postings


def audit(train_path, validation_path, question_paths):
    validation_tokens = [words(row["text"]) for row in records(validation_path)]
    validation = [shingles(tokens, 5) for tokens in validation_tokens]
    validation_hashes = {
        hashlib.sha256(" ".join(tokens).encode()).digest() for tokens in validation_tokens if tokens
    }
    postings = validation_index(validation)
    prefix_keys = set(postings)
    questions = [
        (f"{path.stem}-{index:02d}", words(row["question"]))
        for path in question_paths
        for index, row in enumerate(records(path), 1)
    ]
    if any(not tokens for _, tokens in questions):
        raise ValueError("Benchmark contains a question with no normalizable words")
    question_shingles = [shingles(tokens, 8) for _, tokens in questions]
    question_vocab = set().union(*question_shingles)
    question_texts = [" " + " ".join(tokens) + " " for _, tokens in questions]
    benchmark = [
        {"sample_id": identifier, "normalized_words": len(tokens),
         "exact_substring_hits": 0, "max_distinct_8gram_coverage": 0.0}
        for identifier, tokens in questions
    ]
    exact_cross_split = 0
    near_pairs = []
    train_count = 0
    for train_row, row in enumerate(records(train_path)):
        train_count += 1
        tokens = words(row["text"])
        normal = " ".join(tokens)
        exact_cross_split += bool(tokens) and hashlib.sha256(normal.encode()).digest() in validation_hashes
        document = shingles(tokens, 5)
        candidates = {index for shingle in document & prefix_keys for index in postings[shingle]}
        for index in sorted(candidates):
            test = validation[index]
            if 5 * min(len(document), len(test)) < 4 * max(len(document), len(test)):
                continue
            matched = len(document & test)
            total = len(document) + len(test) - matched
            if 5 * matched >= 4 * total:
                near_pairs.append({"train_row": train_row, "validation_row": index, "jaccard": matched / total})
        if not questions:
            continue
        padded = " " + normal + " "
        seen = shingles(tokens, 8) & question_vocab
        for i, (query, windows) in enumerate(zip(question_texts, question_shingles, strict=True)):
            benchmark[i]["exact_substring_hits"] += query in padded
            if windows:
                coverage = len(seen & windows) / len(windows)
                benchmark[i]["max_distinct_8gram_coverage"] = max(benchmark[i]["max_distinct_8gram_coverage"], coverage)

    return {
        "normalization": "Unicode NFKC, casefold, Unicode alphanumeric words; digits retained",
        "train_documents": train_count, "validation_documents": len(validation),
        "train_sha256": fingerprint(train_path), "validation_sha256": fingerprint(validation_path),
        "train_documents_with_exact_validation_match": exact_cross_split,
        "near_duplicate_min_jaccard": 0.8, "near_duplicate_word_ngram": 5,
        "near_duplicate_pairs": near_pairs,
        "benchmark_question_files": {path.name: fingerprint(path) for path in question_paths},
        "benchmark_containment": benchmark,
        "scope": "Retained split from one source shard. Surface overlap only; no semantic paraphrase search or claim about the full official corpus.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--benchmark-questions", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    print(json.dumps(audit(args.train, args.validation, args.benchmark_questions), indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create reproducible xLLM text chunks from one pinned TxT360-v2 shard."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow
from pyarrow.parquet import ParquetFile

REPO = "IFM/TxT360-v2"
REVISION = "a86bdfb101ebaaf71b445f95fb0f9b9bc2a47511"
CONFIG = "web-high-nltk-qa"
SHARD = f"{CONFIG}/nltk-web-QS-shuffled-High-randomized-questions_merged.chunk0-b16aaf3f69-00377.parquet"
SHARD_SHA256 = "c8ae71fea25e9f852e13ae477232241a760588d3fea38415aaea295cee497e27"
SHARD_BYTES = 464_023_567
SOURCE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{SHARD}"
PROFILE_FIELDS = ("quality_category", "final_bucket", "TopicClassifier", "FormatClassifier")


@dataclass
class Document:
    row: int
    text: str
    lang: str
    subset: str
    fingerprint: str
    profile: dict[str, str]
    released_token_count: int | None


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(lengths):
    ordered = sorted(lengths)
    boundaries = (512, 1024, 2048, 4096, 8192, 16384)
    counts = Counter()
    for length in ordered:
        upper = next((boundary for boundary in boundaries if length < boundary), None)
        counts[str(upper) if upper is not None else "infinity"] += 1
    return {
        "documents": len(ordered),
        "unicode_codepoints": sum(ordered),
        "length_quantiles_nearest_lower_rank": {
            str(q): ordered[(len(ordered) - 1) * q // 100] if ordered else None
            for q in (0, 10, 50, 90, 95, 99, 100)
        },
        "length_bins_exclusive_upper_bound": {
            str(upper): counts[str(upper)] for upper in (*boundaries, "infinity")
        },
    }


def summarize_tokens(counts):
    ordered = sorted(count for count in counts if count is not None)
    if not ordered:
        return None
    return {
        "documents_with_count": len(ordered),
        "total": sum(ordered),
        "quantiles_nearest_lower_rank": {
            str(q): ordered[(len(ordered) - 1) * q // 100]
            for q in (0, 10, 50, 90, 95, 99, 100)
        },
    }


def sample_documents(parquet, size, seed):
    seen = set()
    heap = []
    raw_lengths = []
    unique_lengths = []
    raw_tokens = []
    unique_tokens = []
    raw_languages = Counter()
    unique_languages = Counter()
    rejections = Counter()
    available = parquet.schema_arrow.names
    profile_fields = [name for name in PROFILE_FIELDS if name in available]
    raw_profile = {name: Counter() for name in profile_fields}
    unique_profile = {name: Counter() for name in profile_fields}
    columns = [
        name for name in ("text", "token_count", "meta", "meta.lang", "subset", *profile_fields)
        if name in available
    ]
    if "text" not in columns:
        raise ValueError("Missing required parquet text column")

    row = -1
    for batch in parquet.iter_batches(batch_size=1024, columns=columns):
        for record in batch.to_pylist():
            row += 1
            value = record["text"]
            if not isinstance(value, str) or not value.strip():
                rejections["missing_or_blank_text"] += 1
                continue
            content = value.strip()
            count = record.get("token_count")
            if not isinstance(count, int) or count < 0:
                count = None
            meta = record.get("meta")
            nested_language = meta.get("lang") if isinstance(meta, dict) else None
            language = str(record.get("meta.lang") or nested_language or "unknown")
            profile = {
                key: str(record[key]) if record[key] is not None else "unknown"
                for key in profile_fields
            }
            raw_lengths.append(len(content))
            raw_tokens.append(count)
            raw_languages[language] += 1
            for key, value in profile.items():
                raw_profile[key][value] += 1
            normalized = " ".join(content.split())
            fingerprint = hashlib.sha256(normalized.encode("utf-8")).digest()
            if fingerprint in seen:
                rejections["duplicate_after_whitespace_normalization"] += 1
                continue
            seen.add(fingerprint)
            unique_lengths.append(len(content))
            unique_tokens.append(count)
            unique_languages[language] += 1
            for key, value in profile.items():
                unique_profile[key][value] += 1
            rank = int.from_bytes(hashlib.sha256(f"{seed}:".encode() + fingerprint).digest(), "big")
            if len(heap) < size or rank < -heap[0][0]:
                document = Document(
                    row, content, language, str(record.get("subset") or "unknown"),
                    fingerprint.hex(), profile, count,
                )
                entry = (-rank, row, document)
                if len(heap) < size:
                    heapq.heappush(heap, entry)
                else:
                    heapq.heapreplace(heap, entry)

    if len(heap) != size:
        raise ValueError(f"Requested {size} documents, found only {len(heap)} eligible unique records")
    return (
        [entry[2] for entry in sorted(heap, reverse=True)],
        {
            "rows_scanned": row + 1,
            "rejected": dict(rejections),
            "before_dedup_nonempty": summarize(raw_lengths) | {
                "languages": raw_languages, "released_classifier_fields": raw_profile,
                "released_token_count": summarize_tokens(raw_tokens),
            },
            "after_dedup": summarize(unique_lengths) | {
                "languages": unique_languages, "released_classifier_fields": unique_profile,
                "released_token_count": summarize_tokens(unique_tokens),
            },
            "parquet_columns": available,
            "parquet_row_groups": parquet.metadata.num_row_groups,
        },
    )


def write_split(directory, split, rows):
    target = directory / split
    target.mkdir()
    chunk = target / "web.chunk0.jsonl"
    provenance = directory / f"{split}.provenance.jsonl"
    with chunk.open("w", encoding="utf-8", newline="\n") as output, provenance.open(
        "w", encoding="utf-8", newline="\n"
    ) as index:
        for ordinal, item in enumerate(rows):
            output.write(json.dumps({"text": item.text}, ensure_ascii=False) + "\n")
            index.write(json.dumps({
                "ordinal": ordinal, "source_row": item.row,
                "text_sha256_normalized": item.fingerprint,
            }) + "\n")
    return summarize([len(item.text) for item in rows]) | {
        "file": str(chunk.relative_to(directory)),
        "bytes": chunk.stat().st_size,
        "sha256": file_sha256(chunk),
        "provenance_file": provenance.name,
        "provenance_sha256": file_sha256(provenance),
        "languages": dict(Counter(item.lang for item in rows)),
        "source_subsets": dict(Counter(item.subset for item in rows)),
        "released_token_count": summarize_tokens(
            item.released_token_count for item in rows
        ),
        "released_classifier_fields": {
            key: Counter(item.profile[key] for item in rows if key in item.profile)
            for key in PROFILE_FIELDS if any(key in item.profile for item in rows)
        },
    }


def add_tokenizer_profile(manifest, tokenizer_path, use_bos, splits):
    import tokenizers

    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    manifest["tokenizer_profile"] = {
        "json_sha256": file_sha256(tokenizer_path),
        "library_version": tokenizers.__version__,
        "adds_bos": use_bos,
        "adds_eos": True,
        "scope": "Per-document text tokens before xLLM packing or truncation",
    }
    for split, rows in splits.items():
        lengths = []
        for offset in range(0, len(rows), 64):
            batch = tokenizer.encode_batch(
                [row.text for row in rows[offset:offset + 64]], add_special_tokens=False
            )
            lengths.extend(len(item.ids) + 1 + int(use_bos) for item in batch)
        manifest[split]["k2_tokens_before_packing"] = summarize_tokens(lengths)
        manifest[split]["k2_documents_at_least_tokens"] = {
            str(bound): sum(count >= bound for count in lengths)
            for bound in (512, 1024, 2048, 4096, 8192)
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Pinned source shard: {SOURCE_URL}")
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--train-docs", type=int, default=4096)
    parser.add_argument("--validation-docs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", type=Path, help="Optional pinned K2 tokenizer.json for profiling")
    parser.add_argument("--use-bos", action="store_true", help="Count a BOS token per document when profiling")
    args = parser.parse_args()
    if min(args.train_docs, args.validation_docs) < 1:
        parser.error("each split requires at least one document")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.use_bos and args.tokenizer is None:
        parser.error("--use-bos requires --tokenizer")
    if args.parquet.stat().st_size != SHARD_BYTES or file_sha256(args.parquet) != SHARD_SHA256:
        parser.error("input Parquet does not match the pinned shard size and SHA-256")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    parquet = ParquetFile(args.parquet)
    rows, statistics = sample_documents(parquet, args.train_docs + args.validation_docs, args.seed)
    splits = {"train": rows[args.validation_docs:], "validation": rows[:args.validation_docs]}
    with TemporaryDirectory(prefix=".prepare-data-", dir=args.output.parent) as directory:
        stage = Path(directory) / "data"
        stage.mkdir()
        manifest = {
            "source": {
                "repo": REPO, "revision": REVISION, "config": CONFIG,
                "shard": SHARD, "url": SOURCE_URL, "sha256": SHARD_SHA256,
                "bytes": SHARD_BYTES, "license": "CC BY 4.0", "published_split": "train",
            },
            "selection": {
                "method": "One shard; lowest seeded SHA-256 ranks among unique normalized records; validation receives the first ranks",
                "filter": "Strip leading/trailing whitespace, omit blank or non-string text, deduplicate on whitespace-normalized text SHA-256",
                "seed": args.seed,
                "pyarrow": pyarrow.__version__,
                "train_documents": args.train_docs,
                "validation_documents": args.validation_docs,
            },
            "scan": statistics,
        }
        manifest.update({name: write_split(stage, name, documents) for name, documents in splits.items()})
        if args.tokenizer is not None:
            add_tokenizer_profile(manifest, args.tokenizer, args.use_bos, splits)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(args.output)
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()

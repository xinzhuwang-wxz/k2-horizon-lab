#!/usr/bin/env python3
"""Fit effective IF/STEM task-vector coefficients in a pinned BF16 merge."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def checkpoint(directory):
    tensors = {}
    for shard in sorted(directory.glob("*.safetensors")):
        with shard.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError(f"Invalid safetensors header: {shard.name}")
            header = json.loads(stream.read(size))
        for name, record in header.items():
            if name == "__metadata__":
                continue
            count = math.prod(record["shape"])
            start, end = record["data_offsets"]
            if record["dtype"] != "BF16" or not 0 <= start <= end or end - start != 2 * count:
                raise ValueError(f"Expected BF16 data with matching shape: {name}")
            offset = 8 + size + start
            if name in tensors or offset + 2 * count > shard.stat().st_size:
                raise ValueError(f"Duplicate or truncated tensor: {name}")
            tensors[name] = (shard, offset, tuple(record["shape"]))
    if not tensors:
        raise ValueError(f"No safetensors weights in {directory}")
    return tensors


def read_bits(record):
    shard, offset, shape = record
    return np.memmap(shard, dtype="<u2", mode="r", offset=offset, shape=(math.prod(shape),))


def decode(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16_bits(values):
    # FP32 → BF16 round-to-nearest-even. Magnitudes in these checkpoints are finite.
    words = values.astype(np.float32, copy=False).view(np.uint32)
    return ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def sample_indices(seed, name, count, cap):
    if count <= cap:
        return slice(None)
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return np.sort(rng.choice(count, size=cap, replace=False))


def blocks(records, indices, chunk_size):
    sources = [read_bits(record) for record in records]
    if indices is None:
        for start in range(0, len(sources[0]), chunk_size):
            yield [source[start:start + chunk_size] for source in sources]
    else:
        yield [source[indices] for source in sources]


def deltas(values):
    base, expert_if, expert_stem, merged = map(decode, values)
    if not all(np.isfinite(row).all() for row in (base, expert_if, expert_stem, merged)):
        raise ValueError("Nonfinite checkpoint weights are outside this BF16 comparison")
    return base, expert_if - base, expert_stem - base, merged - base


def fit(rows, chunk_size, seed, cap):
    gram = np.zeros((2, 2), dtype=np.float64)
    target_cross = np.zeros(2, dtype=np.float64)
    count = 0
    informative = 0
    for name, records, size in rows:
        for values in blocks(records, sample_indices(seed, name, size, cap), chunk_size):
            _, d_if, d_stem, d_observed = deltas(values)
            matrix = np.column_stack((d_if, d_stem)).astype(np.float64)
            gram += matrix.T @ matrix
            target_cross += matrix.T @ d_observed.astype(np.float64)
            count += len(matrix)
            informative += int(np.count_nonzero(np.any(matrix != 0, axis=1)))
    coeff, _, rank, singular_values = np.linalg.lstsq(gram, target_cross, rcond=None)
    if rank != 2:
        raise ValueError(f"Cannot identify two independent coefficients, Gram rank {rank}")
    return {
        "inferred_if_coefficient": float(coeff[0]),
        "inferred_stem_coefficient": float(coeff[1]),
        "sampled_coordinates": count,
        "coordinates_with_any_expert_delta": informative,
        "gram_rank": int(rank),
        "gram_condition_number": float(singular_values[0] / singular_values[-1]),
    }


class Summary:
    def __init__(self):
        self.total = 0
        self.exact = 0
        self.changed = 0
        self.exact_changed = 0
        self.sse = 0.0
        self.max_error = 0.0

    def add(self, predicted, observed, changed):
        exact = predicted == observed
        difference = decode(predicted).astype(np.float64) - decode(observed)
        self.total += len(observed)
        self.exact += int(np.count_nonzero(exact))
        self.changed += int(np.count_nonzero(changed))
        self.exact_changed += int(np.count_nonzero(exact & changed))
        self.sse += float(np.sum(difference**2))
        self.max_error = max(self.max_error, float(np.max(np.abs(difference), initial=0)))

    def result(self):
        return {
            "coordinates": self.total,
            "bf16_exact": self.exact,
            "bf16_exact_fraction": self.exact / self.total,
            "published_changes_vs_base": self.changed,
            "bf16_exact_on_published_changes": self.exact_changed,
            "bf16_exact_fraction_on_published_changes": (
                self.exact_changed / self.changed if self.changed else None
            ),
            "rmse_after_bf16_cast": math.sqrt(self.sse / self.total),
            "max_abs_error_after_bf16_cast": self.max_error,
        }


def coefficients(a, b):
    return {
        "fitted_least_squares": (a, b),
        "manifest_values_as_effective_coefficients": (1.0, 0.5),
        "manifest_values_swapped": (0.5, 1.0),
        "balanced_deltas": (0.5, 0.5),
        "unit_deltas": (1.0, 1.0),
        "code2_only": (0.0, 0.0),
    }


def prefix_probe(paths, name, count):
    values, inputs, shapes = [], [], []
    for path in paths:
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError(f"Invalid safetensors header: {path.name}")
            record = json.loads(stream.read(size))[name]
            shape = tuple(record["shape"])
            start, end = record["data_offsets"]
            if record["dtype"] != "BF16" or count > math.prod(shape) or 2 * count > end - start:
                raise ValueError(f"Expected a sufficient BF16 prefix in {path.name}")
            stream.seek(8 + size + start)
            payload = stream.read(2 * count)
        if len(payload) != 2 * count:
            raise ValueError(f"Insufficient downloaded prefix in {path.name}")
        values.append(np.frombuffer(payload, dtype="<u2"))
        inputs.append({"file": path.name, "prefix_sha256": hashlib.sha256(payload).hexdigest()})
        shapes.append(shape)
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ValueError("Prefix tensor shapes differ across inputs")

    base, d_if, d_stem, observed_delta = deltas(values)
    mask = np.arange(count) % 4 == 0
    design = np.column_stack((d_if[~mask], d_stem[~mask])).astype(np.float64)
    w, _, rank, _ = np.linalg.lstsq(design, observed_delta[~mask].astype(np.float64), rcond=None)
    if rank != 2:
        raise ValueError(f"Cannot identify two independent coefficients, design rank {rank}")
    scores = {}
    for recipe, (a, b) in coefficients(*map(float, w)).items():
        prediction = bf16_bits((base[mask] + np.float32(a) * d_if[mask]) + np.float32(b) * d_stem[mask])
        score = Summary()
        score.add(prediction, values[3][mask], values[0][mask] != values[3][mask])
        scores[recipe] = {"effective_coefficients": [a, b], **score.result()}
    return {
        "scope": "Fixed prefix of one tensor; at most prefix payload hashes, no full-shard identity.",
        "tensor": name, "prefix_coordinates": count, "input_order": ["Code2", "IF", "STEM", "published_merge"],
        "inputs": inputs, "fit_coordinate_count": len(design),
        "heldout_scope": "every fourth coordinate in fixed prefix, zero-based",
        "heldout_coordinate_count": int(mask.sum()), "bf16_candidates": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code2", type=Path)
    parser.add_argument("expert_if", type=Path)
    parser.add_argument("expert_stem", type=Path)
    parser.add_argument("published_merge", type=Path)
    parser.add_argument("--sample-per-tensor", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=2**20)
    parser.add_argument("--full", action="store_true", help="Check every coordinate; retain the disjoint held-out summary.")
    parser.add_argument("--replay", type=Path, help="Compare a merge360 output to the published tensors as well.")
    parser.add_argument("--prefix-tensor", help="Inspect one tensor from four raw shard files, including partial downloads.")
    parser.add_argument("--prefix-coordinates", type=int, default=2**20)
    args = parser.parse_args()
    if args.prefix_tensor:
        if not 4 <= args.prefix_coordinates <= 2**22 or args.full or args.replay:
            parser.error("prefix mode requires 4 to 4,194,304 coordinates and no full or replay options")
        paths = (args.code2, args.expert_if, args.expert_stem, args.published_merge)
        result = prefix_probe(paths, args.prefix_tensor, args.prefix_coordinates)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.sample_per_tensor < 1 or args.chunk_size < 1:
        parser.error("sample size and chunk size must be positive")
    inputs = [checkpoint(path) for path in (args.code2, args.expert_if, args.expert_stem, args.published_merge)]
    names = sorted(inputs[0])
    replay = checkpoint(args.replay) if args.replay else None
    if replay is not None and set(replay) != set(names):
        parser.error("replay tensor names differ from the published tensors")
    if len(names) < 2 or any(set(source) != set(names) for source in inputs[1:]):
        parser.error("need at least two tensors and identical tensor names in every directory")
    train_rows, heldout_rows, rows = [], [], []
    for index, name in enumerate(names):
        records = [source[name] for source in inputs]
        if replay is not None and replay[name][2] != records[0][2]:
            parser.error(f"replay tensor shape mismatch: {name}")
        if any(record[2] != records[0][2] for record in records[1:]):
            parser.error(f"tensor shape mismatch: {name}")
        count = math.prod(records[0][2])
        if count:
            row = (name, records, count)
            rows.append(row)
            (heldout_rows if index % 4 == 0 else train_rows).append(row)
    if not train_rows or not heldout_rows:
        parser.error("both the fit and held-out partitions must have nonempty tensors")

    fitted = fit(train_rows, args.chunk_size, args.seed, args.sample_per_tensor)
    recipes = coefficients(fitted["inferred_if_coefficient"], fitted["inferred_stem_coefficient"])
    candidate_names = [*recipes, "merge360_replay"] if replay is not None else list(recipes)
    heldout = {recipe: Summary() for recipe in candidate_names}
    all_results = {recipe: Summary() for recipe in candidate_names} if args.full else None
    heldout_names = {row[0] for row in heldout_rows}
    for name, records, count in rows if args.full else heldout_rows:
        indices = None if args.full else sample_indices(args.seed, name, count, args.sample_per_tensor)
        sources = [*records, replay[name]] if replay is not None else records
        for bits in blocks(sources, indices, args.chunk_size):
            base, d_if, d_stem, _ = deltas(bits[:4])
            changed = bits[0] != bits[3]
            predictions = (
                (recipe, bf16_bits((base + np.float32(a) * d_if) + np.float32(b) * d_stem))
                for recipe, (a, b) in recipes.items()
            )
            # The original fused arithmetic can differ at individual rounding ties.
            if replay is not None:
                predictions = (*predictions, ("merge360_replay", bits[4]))
            for recipe, prediction in predictions:
                if name in heldout_names:
                    heldout[recipe].add(prediction, bits[3], changed)
                if all_results is not None:
                    all_results[recipe].add(prediction, bits[3], changed)
    result = {
        "formula": "BF16(Code2 + a*(IF-Code2) + b*(STEM-Code2))",
        "fit_target": "observed BF16 merged delta, unweighted least squares in FP64 over sampled coordinates",
        "fit": fitted,
        "layout": {"compatible_tensors": len(names), "total_coordinates": sum(row[2] for row in rows),
                   "fit_tensors": len(train_rows), "heldout_tensors": len(heldout_rows),
                   "holdout_selection": "zero-based sorted tensor index modulo four equals zero",
                   "sample_per_tensor": args.sample_per_tensor, "seed": args.seed},
        "candidate_effective_coefficients_if_stem": recipes,
        "heldout": {key: value.result() for key, value in heldout.items()},
        "heldout_scope": "every coordinate in held-out tensors" if args.full else "sampled coordinates in held-out tensors",
    }
    if all_results is not None:
        result["all_tensor_scan"] = {key: value.result() for key, value in all_results.items()}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

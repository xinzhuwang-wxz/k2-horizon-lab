#!/usr/bin/env python3
"""Run a paired forced-choice passkey diagnostic on two local HF checkpoints."""

import argparse
from contextlib import redirect_stdout
import gc
import hashlib
import json
from pathlib import Path
import struct
import sys
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

LENGTHS = (2048, 8192, 16384)
DEPTH_PERCENTILES = (10, 50, 90)
HEADER = (
    "Read the archive and remember the letter assigned to the key ORCHID-731. "
    "Return only that letter when asked.\n"
)
DISTRACTOR = (
    "The archive clerk sorted the folders by date. The shelves near the window "
    "hold meeting notes, maintenance reports, and ordinary receipts. The office "
    "was quiet, and nothing on this page changes the filing procedure.\n"
)
KEY_PREFIX = "\nThe key ORCHID-731 has the value"
KEY_SUFFIX = ".\n"
QUESTION = "\nWhat is the value of key ORCHID-731? Respond with A or B only.\nAnswer:"
LABELS = ("A", "B")
ALLOCATOR_CAP_GIB = 24
MIN_FREE_GIB = 40


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def assemble_cases(tokenizers):
    strings = [HEADER, DISTRACTOR, KEY_PREFIX, KEY_SUFFIX, QUESTION, " A", " B"]
    tokenized = {}
    for text in strings:
        expected = tokenizers[0].encode(text, add_special_tokens=False)
        if not expected or any(t.encode(text, add_special_tokens=False) != expected for t in tokenizers):
            raise RuntimeError("Tokenizers disagree on a probe fragment")
        tokenized[text] = expected
    if any(len(tokenized[f" {label}"]) != 1 for label in LABELS):
        raise RuntimeError("Probe labels must each be one distinct next token")
    candidate_ids = {label: tokenized[f" {label}"][0] for label in LABELS}
    if len(set(candidate_ids.values())) != len(LABELS):
        raise RuntimeError("A and B do not have distinct token IDs")

    for tokenizer in tokenizers:
        for label in LABELS:
            if tokenizer.encode(QUESTION + f" {label}", add_special_tokens=False) != tokenized[QUESTION] + [candidate_ids[label]]:
                raise RuntimeError("Label is not the intended continuation at the answer boundary")

    def filler(length):
        repeated, remainder = divmod(length, len(tokenized[DISTRACTOR]))
        return tokenized[DISTRACTOR] * repeated + tokenized[DISTRACTOR][:remainder]

    cases = []
    for length in LENGTHS:
        for depth in DEPTH_PERCENTILES:
            key_index = (length - 1) * depth // 100
            prefix_length = key_index - len(tokenized[HEADER]) - len(tokenized[KEY_PREFIX])
            suffix_length = length - key_index - 1 - len(tokenized[KEY_SUFFIX]) - len(tokenized[QUESTION])
            if min(prefix_length, suffix_length) < 0:
                raise RuntimeError("Key location overlaps a fixed prompt fragment")

            prefix = tokenized[HEADER] + filler(prefix_length) + tokenized[KEY_PREFIX]
            suffix = tokenized[KEY_SUFFIX] + filler(suffix_length) + tokenized[QUESTION]
            if len(prefix) != key_index or len(prefix) + 1 + len(suffix) != length:
                raise RuntimeError("Internal token-budget mismatch")

            text_by_label = {}
            for label in LABELS:
                tokens = prefix + [candidate_ids[label]] + suffix
                decodes = [t.decode(tokens, skip_special_tokens=False) for t in tokenizers]
                if decodes[0] != decodes[1] or KEY_PREFIX + f" {label}" + KEY_SUFFIX not in decodes[0]:
                    raise RuntimeError("Decoded prompt or key differs across tokenizers")

                text_by_label[label] = decodes[0]
                cases.append({
                    "pair_id": f"n{length}-p{depth}",
                    "input_tokens": length,
                    "generation_tokens": 0,
                    "last_logit_position_zero_based": length - 1,
                    "requested_key_depth_percent": depth,
                    "key_label_token_index_zero_based": key_index,
                    "key_record_start_token_index_zero_based": key_index - len(tokenized[KEY_PREFIX]),
                    "key_record_end_exclusive_token_index": key_index + 1 + len(tokenized[KEY_SUFFIX]),
                    "question_start_token_index_zero_based": length - len(tokenized[QUESTION]),
                    "tokens_after_key_label_through_prompt_end": length - 1 - key_index,
                    "expected": label,
                    "token_ids_sha256_uint32_little_endian": digest_bytes(struct.pack(f"<{length}I", *tokens)),
                    "paired_tokens_with_key_label_removed_sha256": digest_bytes(
                        struct.pack(f"<{length - 1}I", *(prefix + suffix))
                    ),
                    "decoded_prompt_utf8_sha256": digest_bytes(decodes[0].encode("utf-8")),
                    "decoded_prompt_characters": len(decodes[0]),
                    "tokens": tokens,
                })
            a, b = text_by_label["A"], text_by_label["B"]
            if len(a) != len(b) or sum(x != y for x, y in zip(a, b)) != 1:
                raise RuntimeError("Paired decoded texts must differ by exactly one character")
    return candidate_ids, cases


def score(model_spec, candidate_ids, cases):
    path = model_spec["path"]
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < MIN_FREE_GIB * 2**30:
        raise RuntimeError("GPU0 has insufficient headroom alongside the retained service")

    torch.cuda.reset_peak_memory_stats()
    rows = []
    with torch.inference_mode():
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=True,
            dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
        ).eval()
        for case in cases:
            inputs = torch.tensor([case["tokens"]], device=model.device)
            started = perf_counter()
            logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
            if list(logits.shape) != [1, 1, model_spec["vocab_size"]]:
                raise RuntimeError("Expected one final-position logit vector")
            values = logits[0, 0].float()
            if not torch.isfinite(values).all().item():
                raise RuntimeError("Nonfinite final-position logits")
            selected = values[[candidate_ids[label] for label in LABELS]]
            log_probability = values.log_softmax(dim=0)[[candidate_ids[label] for label in LABELS]]
            candidate_probability = selected.softmax(dim=0)
            a, b = selected.tolist()
            guess = "A" if a > b else "B" if b > a else "tie"
            target_delta = a - b if case["expected"] == "A" else b - a
            rows.append({
                **{k: v for k, v in case.items() if k != "tokens"},
                "predicted_among_a_b": guess,
                "correct": guess == case["expected"],
                "logits": dict(zip(LABELS, [a, b])),
                "log_probability_full_vocab": dict(zip(LABELS, log_probability.tolist())),
                "probability_conditioned_on_a_or_b": dict(zip(LABELS, candidate_probability.tolist())),
                "target_minus_alternative_logit": target_delta,
                "forward_wall_seconds": round(perf_counter() - started, 5),
            })
    peaks = {
        "gpu_free_before_model_load_mib": free_bytes // 2**20,
        "pytorch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
        "pytorch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3),
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()

    summary = {}
    for length in LENGTHS:
        at_length = [row for row in rows if row["input_tokens"] == length]
        paired = [[row for row in at_length if row["requested_key_depth_percent"] == p] for p in DEPTH_PERCENTILES]
        summary[str(length)] = {
            "correct": sum(row["correct"] for row in at_length),
            "decisions": len(at_length),
            "pairs_both_correct": sum(all(row["correct"] for row in pair) for pair in paired),
            "pairs": len(paired),
        }
    return {"measurements": peaks, "by_length": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mid2", type=Path)
    parser.add_argument("official", type=Path)
    parser.add_argument("--mid2-manifest-sha256", required=True)
    parser.add_argument("--official-revision", required=True)
    parser.add_argument("--official-weight-sha256", required=True)
    args = parser.parse_args()

    paths = (args.mid2, args.official)
    for path, filename, digest in (
        (args.mid2, "SHA256SUMS", args.mid2_manifest_sha256),
        (args.official, "model-00000-of-00001.safetensors", args.official_weight_sha256),
    ):
        if digest_file(path / filename) != digest:
            raise RuntimeError(f"Frozen artifact checksum mismatch for {path / filename}")
    configs = [json.loads((path / "config.json").read_text()) for path in paths]
    for config in configs:
        if config["max_position_embeddings"] < max(LENGTHS):
            raise RuntimeError("Probe length exceeds model's exported context limit")
    if configs[0]["vocab_size"] != configs[1]["vocab_size"]:
        raise RuntimeError("Comparing logits requires equal vocabulary sizes here")

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only physical GPU0 before launching this diagnostic")
    memory_limit = ALLOCATOR_CAP_GIB * 2**30
    _, total_bytes = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(memory_limit / total_bytes)

    with redirect_stdout(sys.stderr):
        tokenizers = [AutoTokenizer.from_pretrained(p, local_files_only=True, trust_remote_code=True) for p in paths]
        candidate_ids, cases = assemble_cases(tokenizers)
        model_records = []
        for name, path, config in zip(("self_trained_mid2", "official_reference"), paths, configs):
            spec = {
                "name": name,
                "path": path,
                "vocab_size": config["vocab_size"],
                "configured_context": config["max_position_embeddings"],
                "rope_parameters": config["rope_parameters"],
                "config_json_sha256": digest_file(path / "config.json"),
                "tokenizer_json_sha256": digest_file(path / "tokenizer.json"),
            }
            if name == "self_trained_mid2":
                spec["checkpoint_manifest_sha256"] = args.mid2_manifest_sha256
            else:
                spec["checkpoint_revision"] = args.official_revision
                spec["weight_sha256"] = args.official_weight_sha256
            measurements = score(spec, candidate_ids, cases)
            model_records.append({**spec, "path": str(path), **measurements})

    print(json.dumps({
        "diagnostic": "paired last-position ORCHID-731 passkey",
        "scope": (
            "Synthetic raw prompts with one planted key and repetitive fixed distractors; "
            "two-candidate last-logit scoring, zero generated tokens, one prompt family across three positions. "
            "This does not assess open generation, long-document reasoning, or a causal comparison of context training."
        ),
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "dtype": "bfloat16",
            "attention_backend_requested": "sdpa",
            "use_cache": False,
            "torch_allocator_cap_gib": ALLOCATOR_CAP_GIB,
            "gpu_free_before_each_load_guard_gib": MIN_FREE_GIB,
        },
        "paired_design": {
            "input_lengths": LENGTHS,
            "requested_key_depth_percent": DEPTH_PERCENTILES,
            "candidate_strings": {"A": " A", "B": " B"},
            "candidate_token_ids": candidate_ids,
            "same_token_ids_across_models": True,
            "pair_differs_by_one_token_and_one_decoded_character": True,
            "row_prompt_hash_contains_all_tokens_including_actual_label": True,
            "header": HEADER,
            "repeated_distractor_fragment": DISTRACTOR,
            "key_template": KEY_PREFIX + " {label}" + KEY_SUFFIX,
            "final_question": QUESTION,
        },
        "models": model_records,
    }, indent=2))


if __name__ == "__main__":
    main()

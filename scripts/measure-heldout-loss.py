#!/usr/bin/env python3
"""Measure teacher-forced next-token loss over a fixed JSONL validation split."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from math import exp
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()
    if args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2")

    with redirect_stdout(sys.stderr):
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=True,
            dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager",
        ).eval()
    content = args.validation.read_bytes()
    rows = []
    with torch.inference_mode():
        for index, line in enumerate(content.splitlines()):
            ids = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False)
            ids.append(tokenizer.eos_token_id)
            if len(ids) < 2:
                continue
            clipped = len(ids) > args.max_tokens
            tensor = torch.tensor([ids[:args.max_tokens]], device=model.device)
            logits = model(input_ids=tensor, use_cache=False).logits[0, :-1]
            loss = F.cross_entropy(logits.float(), tensor[0, 1:], reduction="sum").item()
            rows.append({
                "validation_row": index, "clipped": clipped,
                "targets": tensor.shape[1] - 1, "nll_sum": loss,
            })
    total_targets = sum(row["targets"] for row in rows)
    if not total_targets:
        raise ValueError("Validation split has no usable target tokens")
    nll = sum(row["nll_sum"] for row in rows) / total_targets
    print(json.dumps({
        "revision": args.revision,
        "split_sha256": hashlib.sha256(content).hexdigest(),
        "max_tokens_per_document": args.max_tokens,
        "document_count": len(rows),
        "documents_clipped": sum(row["clipped"] for row in rows),
        "target_tokens": total_targets,
        "nll_per_target": nll, "perplexity": exp(nll), "rows": rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

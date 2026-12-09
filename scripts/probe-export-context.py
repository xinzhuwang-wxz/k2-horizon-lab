#!/usr/bin/env python3
"""Verify one real full-length forward on a locally exported checkpoint."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--length", type=int, required=True)
    args = parser.parse_args()
    if args.length < 2:
        parser.error("--length must be at least 2")

    config = json.loads((args.model / "config.json").read_text())
    if args.length > config["max_position_embeddings"]:
        parser.error("Requested length exceeds the exported context configuration")

    validation = args.validation.read_bytes()
    with redirect_stdout(sys.stderr):
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
        for row, raw in enumerate(validation.splitlines()):
            ids = tokenizer.encode(json.loads(raw)["text"], add_special_tokens=False)
            if len(ids) >= args.length:
                break
        else:
            raise ValueError("No single validation document reaches the requested token length")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16,
            device_map="cuda:0", attn_implementation="sdpa",
        ).eval()
        inputs = torch.tensor([ids[:args.length]], device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits

    shape = [1, 1, config["vocab_size"]]
    if list(logits.shape) != shape or not torch.isfinite(logits).all().item():
        raise RuntimeError("Unexpected output shape or nonfinite last-position logits")
    print(json.dumps({
        "input_shape": list(inputs.shape),
        "output_shape": shape,
        "validation_row": row,
        "document_tokens_before_truncation": len(ids),
        "validation_sha256": hashlib.sha256(validation).hexdigest(),
        "checkpoint_manifest_sha256": hashlib.sha256((args.model / "SHA256SUMS").read_bytes()).hexdigest(),
        "rope_parameters": config["rope_parameters"],
        "dtype": "bfloat16",
        "attention_backend": "sdpa",
        "finite_last_position_logits": True,
        "scope": "One held-out document prefix, one full-context forward. No long-context quality or decoding claim.",
    }, indent=2))


if __name__ == "__main__":
    main()

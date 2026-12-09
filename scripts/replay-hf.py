#!/usr/bin/env python3
"""Generate with a local checkpoint and record a small inference receipt."""
import argparse
from contextlib import redirect_stdout
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    with redirect_stdout(sys.stderr):
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=True,
            dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager",
        ).eval()
    prompt = args.prompt
    if args.chat:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, reasoning_effort="high",
        )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=not args.chat)
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)

    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
        )
    torch.cuda.synchronize()
    wall_seconds = perf_counter() - start
    generated = outputs[0, inputs.input_ids.shape[1]:].tolist()
    decoded = tokenizer.decode(generated, skip_special_tokens=False)
    if not generated:
        raise RuntimeError("Generation returned no new tokens")
    print(json.dumps({
        "revision": args.revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "attention_backend": "eager",
        "prompt": args.prompt,
        "chat": args.chat,
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
        "input_tokens": inputs.input_ids.shape[1],
        "output_tokens": len(generated),
        "output_ids": generated,
        "output": decoded,
        "generation_wall_seconds_single_run": round(wall_seconds, 6),
        "purpose": "generation smoke test",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

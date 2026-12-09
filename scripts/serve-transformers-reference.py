#!/usr/bin/env python3
"""Run the upstream Transformers serving CLI for a local, pinned K2 checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys

import transformers
from transformers.cli.transformers import main as transformers_cli
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=30110)
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    config = json.loads((model / "config.json").read_text())
    architecture = "K2HorizonForCausalLM"
    module = "modeling_k2_horizon.K2HorizonForCausalLM"
    if config.get("architectures") != [architecture] or config.get("auto_map", {}).get("AutoModelForCausalLM") != module:
        parser.error("Expected a local K2 Horizon text generation configuration")
    if not (model / "model.safetensors.index.json").is_file():
        parser.error("Expected a local safetensors shard index")

    # Transformers 5.15 serve resolves the architecture as a top-level attribute.
    # Register the same reviewed local class that AutoModelForCausalLM would use.
    model_class = get_class_from_dynamic_module(module, str(model), local_files_only=True)
    setattr(transformers, architecture, model_class)
    os.chdir(model.parent)
    sys.argv[:] = [
        sys.argv[0], "serve", "--host", "127.0.0.1", "--port", str(args.port),
        "--device", "cuda:0", "--dtype", "bfloat16", "--trust-remote-code",
        "--attn-implementation", args.attention, model.name,
    ]
    transformers_cli()


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
phase=${2:-baseline}
cd "$lab_dir"
case "$phase" in
  baseline)
    checkpoint="$PWD/runs/pretraining-smoke/checkpoints/checkpoint_00000100"
    output_dir="$PWD/models/pretraining-smoke-hf"
    xllm="$PWD/src/xllm"
    ;;
  swift-baseline)
    checkpoint="$PWD/runs/pretraining-swift-baseline/checkpoints/checkpoint_00000100"
    output_dir="$PWD/models/pretraining-swift-baseline-hf"
    xllm="$PWD/src/xllm-swift-probe"
    ;;
  swift-pilot)
    checkpoint="$PWD/runs/pretraining-swift-pilot/checkpoints/checkpoint_00000005"
    output_dir="$PWD/models/pretraining-swift-pilot-hf"
    xllm="$PWD/src/xllm-swift-probe"
    ;;
  *)
    printf 'Expected baseline, swift-baseline or swift-pilot, got %s\n' "$phase" >&2
    exit 2
    ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$xllm:$PWD/src/xbridges${PYTHONPATH:+:$PYTHONPATH}"
export ENABLE_FLASH_ATTENTION_3=FALSE ENABLE_FLASH_ATTENTION_4=FALSE
test "$(git -C src/xbridges rev-parse HEAD)" = 8b3874ff649e8eb7f968918b1e0afc2280cbeda4

tokenizer="$PWD/models/pretrain-tokenizer"
test -s "$checkpoint/config.json"
"$PWD/training-env/bin/python" -m pip install --no-cache-dir --index-url https://pypi.org/simple --no-deps accelerate==1.12.0
"$PWD/training-env/bin/python" -m xbridges.huggingface.xllm_to_hf_main \
  --xllm_dir "$checkpoint" --tokenizer_dir "$tokenizer" --save_dir "$output_dir"

"$PWD/training-env/bin/torchrun" --standalone --nproc_per_node=1 \
  -m xbridges.huggingface.validate \
  --xllm_dir "$checkpoint" --tokenizer_dir "$tokenizer" \
  --xllm_device cuda:0 --hf_device cuda:0 > "$PWD/logs/export-$phase-logit-validation.log" 2>&1
grep '^max_diff_' "$PWD/logs/export-$phase-logit-validation.log"

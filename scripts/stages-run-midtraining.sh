#!/usr/bin/env bash
set -euo pipefail

usage='Usage: stages-run-midtraining.sh {extend|mid1|mid2} XLLM_DIR TORCHRUN PARENT_CHECKPOINT TRAIN_JSONL_DIR TOKENIZER_DIR NEW_OUTPUT_DIR [--dry-run]'
if (( $# < 7 || $# > 8 )) || { (( $# == 8 )) && [[ "$8" != --dry-run ]]; }; then
  printf '%s\n' "$usage" >&2
  exit 2
fi

stage=$1
xllm=$(cd "$2" && pwd)
torchrun="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
parent=$(cd "$4" && pwd)
data=$(cd "$5" && pwd)
tokenizer=$(cd "$6" && pwd)
output="$(cd "$(dirname "$7")" && pwd)/$(basename "$7")"
test -x "$torchrun"
test -f "$parent/config.json"
test -d "$parent/sharded_model.tp00" || test -d "$parent/full_model.tp00"
test -f "$tokenizer/tokenizer.json"
if [[ -e "$output" || -L "$output" ]]; then
  printf 'Stage requires a new output directory: %s\n' "$output" >&2
  exit 1
fi
if [[ "$data" == *:* || "$data" == *,* ]]; then
  printf 'The upstream data mixer treats : and , as delimiters.\n' >&2
  exit 1
fi

# One stage per invocation, so the parent checkpoint can be validated before a
# longer window is tested. These are reduced lengths and local LR choices.
case "$stage" in
  extend) seq_len=4096; lr=0.0002; decay=0.1; steps=8 ;;
  mid1) seq_len=8192; lr=0.0002; decay=0.1; steps=16 ;;
  mid2) seq_len=16384; lr=0.00005; decay=0.06; steps=16 ;;
  *) printf '%s\n' "$usage" >&2; exit 2 ;;
esac

command=(
  "$torchrun" --standalone --nproc_per_node=1 train.py
  --model k2-horizon-0.9B
  --model.causal_attn_backend flash --model.chunk_size 1024 --model.rope_base 1000000
  --model.layerwise_ckpt true
  --data "${data}:1.0:text:text"
  --tokenizer.type huggingface --tokenizer.path "$tokenizer"
  --dataloader.packing_type bestfit --dataloader.buffer_size 512
  --batch_size 1 --seq_len "$seq_len" --dtype bf16 --seed 1
  --base_model_dir "$parent" --reload_base_optim_state false
  --optim.optimizer adamw --optim.adamw.lr "$lr" --optim.adamw.weight_decay "$decay"
  --optim.scheduler cosine
  --optim.warmup 2 --optim.lr_end_ratio 0.01
  --steps "$steps" --log_freq 1 --dump_freq "$steps" --eval_freq -1
  --keep_eval_checkpoints false --keep_n_last_checkpoints 1 --dump_dir "$output"
)
if [[ "${8:-}" == --dry-run ]]; then
  printf 'cd %q\n' "$xllm"
  printf '%q ' "${command[@]}"
  printf '\n'
else
  cd "$xllm"
  exec "${command[@]}"
fi

#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
phase=${2:-fresh}
cd "$lab_dir"
source_dir="$PWD/src/xllm-swift-probe"
training_env="$PWD/training-env"
data_dir="$PWD/data/tx360-smoke/train"
tokenizer_dir="$PWD/models/pretrain-tokenizer"
output_dir="$PWD/runs/pretraining-swift-pilot"
test "$(git -C "$source_dir" rev-parse HEAD)" = 023d5e09652f3d89b2801a8d2879ce553e171024
test -f "$tokenizer_dir/tokenizer.json"
test -s "$data_dir/web.chunk0.jsonl"
mkdir -p runs
steps=5
warmup=2
dump_freq=5
case "$phase" in
  fresh)
    mkdir "$output_dir"
    ;;
  baseline)
    test -s "$output_dir/checkpoints/checkpoint_00000005/config.json"
    output_dir="$PWD/runs/pretraining-swift-baseline"
    mkdir "$output_dir"
    steps=100
    warmup=10
    dump_freq=100
    ;;
  resume)
    checkpoint="$output_dir/checkpoints/checkpoint_00000005"
    test -s "$checkpoint/config.json"
    output_dir=${3:?Pass a fresh output directory with space for the resumed checkpoint}
    [[ "$output_dir" = /* ]]
    mkdir "$output_dir"
    mkdir "$output_dir/checkpoints"
    ln -s "$checkpoint" "$output_dir/checkpoints/${checkpoint##*/}"
    steps=6
    ;;
  *)
    printf 'Expected fresh, baseline or resume, got %s\n' "$phase" >&2
    exit 2
    ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export ENABLE_FLASH_ATTENTION_3=FALSE ENABLE_FLASH_ATTENTION_4=FALSE
cd "$source_dir"
exec "$training_env/bin/torchrun" --standalone --nproc_per_node=1 train.py \
  --model k2-horizon-0.9B \
  --model.causal_attn_backend swift --model.chunk_size 1024 \
  --data "${data_dir}:1.0:text:text" \
  --tokenizer.type huggingface --tokenizer.path "$tokenizer_dir" \
  --dataloader.packing_type bestfit --dataloader.buffer_size 512 \
  --batch_size 1 --seq_len 1024 --dtype bf16 \
  --seed 1 --steps "$steps" --optim.warmup "$warmup" \
  --log_freq 1 --dump_freq "$dump_freq" --eval_freq -1 \
  --keep_eval_checkpoints false --keep_n_last_checkpoints 2 \
  --dump_dir "$output_dir"

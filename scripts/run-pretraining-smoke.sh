#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
phase=${2:?Pass pilot, fresh or resume}
cd "$lab_dir"
source_dir="$PWD/src/xllm"
training_env="$PWD/training-env"
tokenizer_dir="$PWD/models/pretrain-tokenizer"
data_dir="$PWD/data/tx360-smoke/train"
output_dir="$PWD/runs/pretraining-smoke"
resume_dir="$PWD/runs/pretraining-smoke-resume"
test "$(git -C "$source_dir" rev-parse HEAD)" = 023d5e09652f3d89b2801a8d2879ce553e171024
test -f "$tokenizer_dir/tokenizer.json"
test -s "$data_dir/web.chunk0.jsonl"

steps=100
dump_freq=10
warmup=10
case "$phase" in
  pilot)
    output_dir="$PWD/runs/pretraining-pilot"
    steps=5
    dump_freq=5
    warmup=2
    mkdir -p "$PWD/runs"
    mkdir "$output_dir"
    ;;
  fresh)
    mkdir -p "$PWD/runs"
    mkdir "$output_dir"
    ;;
  resume)
    checkpoint="$output_dir/checkpoints/checkpoint_00000090"
    test -d "$checkpoint"
    mkdir -p "$resume_dir/checkpoints"
    test ! -e "$resume_dir/checkpoints/${checkpoint##*/}"
    cp -a "$checkpoint" "$resume_dir/checkpoints/"
    output_dir="$resume_dir"
    ;;
  *)
    printf 'Expected pilot, fresh or resume, got %s\n' "$phase" >&2
    exit 2
    ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export ENABLE_FLASH_ATTENTION_3=FALSE
export ENABLE_FLASH_ATTENTION_4=FALSE
cd "$source_dir"
exec "$training_env/bin/torchrun" --standalone --nproc_per_node=1 train.py \
  --model k2-horizon-0.9B \
  --model.causal_attn_backend flash --model.chunk_size 1024 \
  --data "${data_dir}:1.0:text:text" \
  --tokenizer.type huggingface --tokenizer.path "$tokenizer_dir" \
  --dataloader.packing_type bestfit --dataloader.buffer_size 512 \
  --batch_size 1 --seq_len 2048 --dtype bf16 \
  --seed 1 --steps "$steps" --optim.warmup "$warmup" \
  --log_freq 1 --dump_freq "$dump_freq" --eval_freq -1 \
  --keep_eval_checkpoints false --keep_n_last_checkpoints 2 \
  --dump_dir "$output_dir"

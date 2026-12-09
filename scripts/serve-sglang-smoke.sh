#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
role=${2:?Pass official or baseline}
port=${3:-30000}
cd "$lab_dir"
args=()
case "$role" in
  official)
    model_dir="$PWD/models/official"
    model_name=k2-official
    args+=(--reasoning-parser k2_horizon)
    ;;
  baseline)
    model_dir="$PWD/models/pretraining-smoke-hf"
    model_name=k2-baseline
    ;;
  *)
    printf 'Expected official or baseline, got %s\n' "$role" >&2
    exit 2
    ;;
esac

test -f "$model_dir/config.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_HOME="$PWD/cuda12.8"
export PATH="$CUDA_HOME/bin:$PATH"
exec "$PWD/serving-env/bin/sglang" serve \
  --model-path "$model_dir" --served-model-name "$model_name" \
  --host 127.0.0.1 --port "$port" --tp 1 --dtype bfloat16 \
  --context-length 4096 --mem-fraction-static 0.45 \
  --attention-backend torch_native --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
  "${args[@]}"

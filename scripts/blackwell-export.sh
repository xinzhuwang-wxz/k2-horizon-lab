#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
checkpoint=${2:?Pass the absolute native checkpoint directory}
output=${3:?Pass the absolute export directory}
cd "$lab_dir"
[[ "$checkpoint" = /* && "$output" = /* ]]
test -s "$checkpoint/config.json"
test "$(git -C src/xbridges rev-parse HEAD)" = 8b3874ff649e8eb7f968918b1e0afc2280cbeda4
export PYTHONPATH="$PWD/src/xbridges${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export CUDA_VISIBLE_DEVICES=
"$PWD/export-env/bin/python" -m xbridges.huggingface.xllm_to_hf_main \
  --xllm_dir "$checkpoint" \
  --tokenizer_dir "$PWD/models/pretrain-tokenizer" \
  --save_dir "$output"
test -s "$output/config.json"
test -s "$output/model.safetensors.index.json"
(
  cd "$output"
  find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum --check SHA256SUMS
)

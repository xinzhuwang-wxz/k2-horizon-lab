#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Usage: stages-run-merge.sh LAB_DIR [--experts-only]}
mode=${2:-full}
if [[ "$mode" != full && "$mode" != --experts-only ]]; then
  printf 'Expected full or --experts-only\n' >&2
  exit 2
fi
cd "$lab_dir"
root=$PWD
python="$root/merge-env/bin/python"
base="$root/models/merge-rl_code2"
expert_if="$root/models/merge-rl_if"
expert_stem="$root/models/merge-rl_stem"
published="$root/models/merge-rl_rl-merged"
replay="$root/models/merge-task-arithmetic-replay"

for path in "$base" "$expert_if" "$expert_stem"; do
  test -s "$path/model-00000-of-00001.safetensors"
  test -s "$path/config.json"
done
if [[ "$mode" == full ]]; then
  for i in {01..28}; do
    test -s "$published/model-000$i-of-00028.safetensors"
  done
fi

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$root/src/rl360-merge/src"
restore=()
if [[ -d "$replay" || -d "$replay.tmp" ]]; then
  restore+=(--resume)
fi
"$python" -m merge360 task-arithmetic \
  --base "$base" --experts "$expert_if" "$expert_stem" \
  --weights 1 0.5 --scale 1.5 --output "$replay" --fetch-threads 2 "${restore[@]}"
"$python" -m merge360 validate "$replay" --method task-arithmetic --tensor-count 255
if [[ "$mode" == full ]]; then
  "$python" "$root/stages-analyze-merge.py" "$base" "$expert_if" "$expert_stem" \
    "$published" > "$root/logs/merge-effective-coefficients.json"
  "$python" "$root/stages-analyze-merge.py" "$base" "$expert_if" "$expert_stem" \
    "$published" --full --replay "$replay" > "$root/logs/merge-full-replay.json"
fi

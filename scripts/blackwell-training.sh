#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
phase=${2:?Pass build-native, install-attention, attention-probe, swift-attention-probe, swift-pilot, swift-ppl, pilot, baseline, baseline-ppl, resume or context8k}
cd "$lab_dir"
lab_dir="$PWD"
source_dir="$lab_dir/src/xllm"
training_python="$lab_dir/training-env/bin/python"
tokenizer_dir="$lab_dir/models/pretrain-tokenizer"
data_dir="$lab_dir/data/tx360-smoke/train"
output_dir="$lab_dir/runs/gpu0-baseline"
training_packages="$lab_dir/training-env/lib/python3.12/site-packages"
xllm_revision=023d5e09652f3d89b2801a8d2879ce553e171024
package_index=${K2_PACKAGE_INDEX:-https://mirrors.cloud.tencent.com/pypi/simple}

if [[ "$phase" == build-native ]]; then
  mkdir -p "$lab_dir/src"
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone "$lab_dir/setup/xllm.bundle" "$source_dir"
    git -C "$source_dir" remote set-url origin https://github.com/ifm-ai/xllm.git
    git -C "$source_dir" apply "$lab_dir/setup/xllm-record-target-count.patch"
  fi
  test "$(git -C "$source_dir" rev-parse HEAD)" = "$xllm_revision"
  if [[ ! -x "$training_python" ]]; then
    /root/miniconda3/bin/python -m venv --system-site-packages "$lab_dir/training-env"
  fi
  export CUDA_HOME=/usr/local/cuda-13.0
  export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=8 PIP_DISABLE_PIP_VERSION_CHECK=1
  "$training_python" -m pip install --no-cache-dir --index-url "$package_index" \
    -r "$source_dir/requirements.txt" "transformers==5.15.0"
  "$training_python" -m pip install --no-deps --no-build-isolation --config-settings editable_mode=compat \
    -e "$source_dir"
  CUDA_VISIBLE_DEVICES=0 "$training_python" -c 'import torch, xllm_extension; print(torch.__version__, xllm_extension.__file__)'
  exit 0
fi

if [[ "$phase" == install-attention ]]; then
  attention_python="$lab_dir/attention-env/bin/python"
  if [[ ! -x "$attention_python" ]]; then
    /root/miniconda3/bin/python -m venv --system-site-packages "$lab_dir/attention-env"
  fi
  export PIP_DISABLE_PIP_VERSION_CHECK=1
  "$attention_python" -m pip install --no-cache-dir --index-url "$package_index" \
    "flash-attn-4[cu13]==4.0.0b42"
  CUDA_VISIBLE_DEVICES=0 "$attention_python" - <<'PYTHON'
import inspect

from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

print(inspect.signature(_flash_attn_fwd))
print(inspect.signature(_flash_attn_bwd))
PYTHON
  exit 0
fi

backend=flash
if [[ "$phase" == swift-attention-probe || "$phase" == swift-pilot || "$phase" == swift-ppl ]]; then
  native_source="$source_dir"
  source_dir="$lab_dir/src/xllm-swift-blackwell"
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone "$lab_dir/setup/xllm.bundle" "$source_dir"
    git -C "$source_dir" apply "$lab_dir/setup/xllm-record-target-count.patch" \
      "$lab_dir/setup/xllm-allow-probe-without-flash.patch"
  fi
  backend=swift
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = "$xllm_revision"

exec 9>"$lab_dir/setup/gpu0.lock"
flock 9
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export ENABLE_FLASH_ATTENTION_3=FALSE ENABLE_FLASH_ATTENTION_4=TRUE
if [[ "$backend" == swift ]]; then
  export ENABLE_FLASH_ATTENTION_4=FALSE
  export PYTHONPATH="$source_dir:$native_source${PYTHONPATH:+:$PYTHONPATH}"
else
  # Use the attention venv so CuTe's package-path .pth files are processed.
  # Add training deps after the standard library, avoiding pathlib shadowing.
  training_python="$lab_dir/attention-env/bin/python"
  printf '%s\n' "$training_packages" >"$lab_dir/attention-env/lib/python3.12/site-packages/zz_xllm_training.pth"
  export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
fi

if [[ "$phase" == attention-probe || "$phase" == swift-attention-probe ]]; then
  cd "$source_dir"
  "$training_python" - "$backend" <<'PY'
import json
import sys
from importlib.metadata import version

import torch

import xllm_extension

backend = sys.argv[1]
assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability() == (12, 0)
torch.manual_seed(1)
q = torch.randn((1, 2048, 32, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn((1, 2048, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn_like(k, requires_grad=True)
offsets = torch.tensor([0, 1024, 2048], dtype=torch.int32, device="cuda")
if backend == "flash":
    from xllm.modules.fused_ops.attention.softmax.flash import FLASH_ATTN_4, flash_attention

    assert FLASH_ATTN_4
    out = flash_attention(q, k, v, offsets, offsets, 1024, 1024, 0.125, 0.0, True, False, True)
else:
    from xllm.modules.fused_ops.attention.softmax.swift import swift_efficient_attention

    segment_ids = (torch.arange(2048, device="cuda") >= 1024).long().unsqueeze(0)
    out = swift_efficient_attention(q, k.repeat_interleave(4, dim=2), v.repeat_interleave(4, dim=2),
                                    segment_ids, segment_ids, 0.125, 0.0, True, True)
assert out.shape == q.shape and torch.isfinite(out).all().item()
out.float().square().mean().backward()
assert all(torch.isfinite(t.grad).all().item() for t in (q, k, v))
print(json.dumps({
    "device": torch.cuda.get_device_name(), "compute_capability": [12, 0],
    "torch": torch.__version__, "backend": backend,
    "flash_attn_4": version("flash-attn-4") if backend == "flash" else None,
    "q_shape": list(q.shape), "kv_shape": list(k.shape), "dtype": "BF16",
    "packed_offsets": offsets.tolist(), "finite_forward": True, "finite_gradients": True,
}))
PY
  exit 0
fi

test -f "$tokenizer_dir/tokenizer.json"
if [[ "$phase" == baseline-ppl || "$phase" == swift-ppl ]]; then
  checkpoint="$output_dir/checkpoints/checkpoint_00000100"
  if [[ "$phase" == swift-ppl ]]; then
    checkpoint="$lab_dir/runs/gpu0-swift-pilot/checkpoints/checkpoint_00000005"
  fi
  validation="$lab_dir/data/tx360-smoke/validation/web.chunk0.jsonl"
  test -s "$checkpoint/config.json"
  test -s "$validation"
  mkdir "$lab_dir/runs/gpu0-$phase"
  cd "$source_dir"
  # FSDP2 on Torch 2.12 keeps version checks on its params. The evaluation
  # loop already disables autograd, so unwrap the stronger inference_mode
  # for this process instead of touching the upstream training source.
  exec "$training_python" -m torch.distributed.run --standalone --nproc_per_node=1 \
    --no-python "$training_python" -c '
import importlib
import runpy

native_inference = importlib.import_module("xllm.inference")
native_inference.inference = native_inference.inference.__wrapped__
runpy.run_path("eval.py", run_name="__main__")
' --checkpoint_dir "$checkpoint" --dump_dir "$lab_dir/runs/gpu0-$phase" \
    --tokenizer_path "$tokenizer_dir" --dtype bf16 \
    --valid.ppl_file_list "$validation" --valid.batch_size 1 --valid.seq_len 2048 --valid.n_batches 16
fi

test -s "$data_dir/web.chunk0.jsonl"
if [[ "$phase" == extend || "$phase" == mid1 || "$phase" == mid2 ]]; then
  case "$phase" in
    extend) parent="$lab_dir/runs/gpu0-baseline/checkpoints/checkpoint_00000100" ;;
    mid1) parent="$lab_dir/runs/gpu0-extend/checkpoints/checkpoint_00000008" ;;
    mid2) parent="$lab_dir/runs/gpu0-mid1/checkpoints/checkpoint_00000016" ;;
  esac
  torchrun="$lab_dir/setup/gpu0-torchrun"
  printf '#!/usr/bin/env bash\nexec %q -m torch.distributed.run "$@"\n' "$training_python" >"$torchrun"
  chmod +x "$torchrun"
  exec bash "$lab_dir/setup/stages-run-midtraining.sh" "$phase" "$source_dir" "$torchrun" \
    "$parent" "$data_dir" "$tokenizer_dir" "$lab_dir/runs/gpu0-$phase"
fi
steps=100
warmup=10
dump_freq=10
sequence_length=2048
case "$phase" in
  pilot|swift-pilot)
    output_dir="$lab_dir/runs/gpu0-$phase"
    steps=5
    warmup=2
    dump_freq=5
    mkdir -p "$lab_dir/runs"
    mkdir "$output_dir"
    ;;
  baseline)
    test -s "$lab_dir/runs/gpu0-pilot/checkpoints/checkpoint_00000005/config.json"
    mkdir "$output_dir"
    ;;
  resume)
    checkpoint="$output_dir/checkpoints/checkpoint_00000090"
    test -s "$checkpoint/config.json"
    output_dir="$lab_dir/runs/gpu0-resume"
    mkdir "$output_dir"
    mkdir "$output_dir/checkpoints"
    cp -al "$checkpoint" "$output_dir/checkpoints/"
    ;;
  context8k)
    test -s "$lab_dir/runs/gpu0-resume/checkpoints/checkpoint_00000100/config.json"
    output_dir="$lab_dir/runs/gpu0-context8k"
    steps=5
    warmup=2
    dump_freq=5
    sequence_length=8192
    mkdir "$output_dir"
    ;;
  *)
    printf 'Expected build-native, install-attention, attention-probe, pilot, baseline, resume or context8k, got %s\n' "$phase" >&2
    exit 2
    ;;
esac

cd "$source_dir"
exec "$training_python" -m torch.distributed.run --standalone --nproc_per_node=1 train.py \
  --model k2-horizon-0.9B --model.causal_attn_backend "$backend" --model.chunk_size 1024 \
  --data "${data_dir}:1.0:text:text" \
  --tokenizer.type huggingface --tokenizer.path "$tokenizer_dir" \
  --dataloader.packing_type bestfit --dataloader.buffer_size 512 \
  --batch_size 1 --seq_len "$sequence_length" --dtype bf16 \
  --seed 1 --steps "$steps" --optim.warmup "$warmup" \
  --log_freq 1 --dump_freq "$dump_freq" --eval_freq -1 \
  --keep_eval_checkpoints false --keep_n_last_checkpoints 2 \
  --dump_dir "$output_dir"

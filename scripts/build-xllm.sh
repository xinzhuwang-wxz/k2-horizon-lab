#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
cd "$lab_dir"
py="$PWD/training-env/bin/python"
export CUDA_HOME="$PWD/cuda12.8"
export PATH="$CUDA_HOME/bin:$PWD/training-env/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=${MAX_JOBS:-8}
export FLASH_ATTN_CUDA_ARCHS=80
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export NVCC_THREADS=2
export TMPDIR="$PWD/build-tmp"
mkdir -p "$TMPDIR" downloads
cuda_headers=$("$py" -c 'from pathlib import Path; import torch; root=Path(torch.__file__).resolve().parent.parent; print(":".join(str(p) for p in sorted((root / "nvidia").glob("*/include"))))')
export CPATH="$cuda_headers${CPATH:+:$CPATH}"
"$CUDA_HOME/bin/nvcc" --version
if ! "$py" -c 'import torch, xllm_extension'; then
  "$py" -m pip install --no-cache-dir -e src/xllm --no-build-isolation --config-settings editable_mode=compat
fi
flash_package="$PWD/downloads/flash_attn-2.8.3.tar.gz"
if [[ ! -f "$flash_package" ]]; then
  curl -fsSL --retry 3 --connect-timeout 15 \
    https://files.pythonhosted.org/packages/3b/b2/8d76c41ad7974ee264754709c22963447f7f8134613fd9ce80984ed0dab7/flash_attn-2.8.3.tar.gz \
    -o "$flash_package.part"
  mv "$flash_package.part" "$flash_package"
fi
printf '%s  %s\n' 1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d "$flash_package" | sha256sum --check -
"$py" -m pip install --no-cache-dir --index-url https://pypi.org/simple --no-build-isolation "$flash_package"
"$py" - <<'PY'
import torch
import xllm_extension
import flash_attn_2_cuda
from flash_attn import flash_attn_func

q, k, v = [torch.randn((1, 64, 8, 64), dtype=torch.bfloat16, device="cuda", requires_grad=True) for _ in range(3)]
y = flash_attn_func(q, k, v, causal=True)
assert y.shape == q.shape
y.float().square().mean().backward()
assert torch.isfinite(q.grad).all().item()
print("xLLM extension import and FlashAttention BF16 forward/backward passed")
PY

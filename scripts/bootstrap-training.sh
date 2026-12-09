#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
xllm_revision=023d5e09652f3d89b2801a8d2879ce553e171024
cd "$lab_dir"
mkdir -p src
if [[ ! -d src/xllm/.git ]]; then
  if [[ -f xllm.bundle ]]; then
    git clone xllm.bundle src/xllm
    git -C src/xllm remote set-url origin https://github.com/ifm-ai/xllm.git
  else
    git -c http.version=HTTP/1.1 clone https://github.com/ifm-ai/xllm.git src/xllm
  fi
fi
git -C src/xllm checkout --detach "$xllm_revision"

if [[ ! -x training-env/bin/python ]]; then
  "${K2_PYTHON:-python3}" -m venv training-env
fi
py="$PWD/training-env/bin/python"
"$py" -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install --no-cache-dir --index-url https://pypi.org/simple \
  -r src/xllm/requirements.txt setuptools wheel numpy 'transformers==5.15.0' huggingface_hub
"$py" - <<'PY'
import torch

device = torch.cuda.get_device_name()
x = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16)
assert (x @ x)[0, 0].item() == 256
print(f"GPU probe passed: {device}; PyTorch {torch.__version__}; CUDA runtime {torch.version.cuda}")
PY

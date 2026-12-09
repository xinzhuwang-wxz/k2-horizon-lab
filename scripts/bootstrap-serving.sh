#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Usage: bootstrap-serving.sh LAB_DIR [--prepare-only]}
mode=${2:-}
if [[ -n "$mode" && "$mode" != --prepare-only ]]; then
  printf 'Unknown argument: %s\n' "$mode" >&2
  exit 2
fi
cd "$lab_dir"

# The K2 merge precedes this official CUDA 12.9 nightly (8770c1db1f).
wheel_name=sglang-0.5.19.dev20260904+g8770c1db1f-cp310-cp310-manylinux_2_34_x86_64.whl
wheel_sha=5930b5c8e5237cf02582d08cf471f0691d05c5c69604d0fdcace4f0414aee3d3
wheel_index=https://sgl-project.github.io/whl/cu129/
torch_index=https://download.pytorch.org/whl/cu129
pypi_index=https://pypi.org/simple
cache="$PWD/downloads/sglang-cu129"
original_wheel="$cache/$wheel_name"
patched_wheel="$cache/adapted/$wheel_name"
mkdir -p "$cache/adapted"

if [[ ! -f "$original_wheel" ]]; then
  curl -fsSL --retry 3 --connect-timeout 15 \
    "https://github.com/sgl-project/whl/releases/download/nightly-2026-09-04-8770c1db1f/$wheel_name" \
    -o "$original_wheel.part"
  mv "$original_wheel.part" "$original_wheel"
fi

# The nightly ships the native model but its default Requires-Dist targets CUDA 13.
# Apply the CUDA 12 recipe from the same revision's Dockerfile. Humming also
# publishes CUDA-specific extras, so select its documented cu12 variant.
python3 - "$original_wheel" "$patched_wheel" "$wheel_sha" <<'PY'
import base64
import csv
import hashlib
import io
from pathlib import Path
import sys
from zipfile import ZipFile

source, output = map(Path, sys.argv[1:3])
expected = sys.argv[3]
actual = hashlib.sha256(source.read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit(f"Nightly wheel SHA-256 mismatch: {actual}")
print(f"Verified SGLang source wheel sha256={actual}")

replacements = {
    "Requires-Dist: cuda-python>=13.0": "Requires-Dist: cuda-python>=12,<13",
    "Requires-Dist: flashinfer_python[cu13]==0.6.18": "Requires-Dist: flashinfer_python[cu12]==0.6.18",
    "Requires-Dist: humming-kernels[cu13]==0.1.12": "Requires-Dist: humming-kernels[cu12]==0.1.12",
    "Requires-Dist: nvidia-cutlass-dsl[cu13]==4.6.2": "Requires-Dist: nvidia-cutlass-dsl==4.6.2",
}

temporary = output.with_suffix(".whl.part")
with ZipFile(source) as original:
    names = original.namelist()
    [metadata_name] = [name for name in names if name.endswith(".dist-info/METADATA")]
    [record_name] = [name for name in names if name.endswith(".dist-info/RECORD")]
    if any(name.endswith((".dist-info/RECORD.jws", ".dist-info/RECORD.p7s")) for name in names):
        raise SystemExit("Cannot rewrite signed wheel metadata")
    metadata = original.read(metadata_name).decode("utf-8")
    for before, after in replacements.items():
        if metadata.splitlines().count(before) != 1:
            raise SystemExit(f"Unexpected wheel metadata: {before}")
        metadata = metadata.replace(before + "\n", after + "\n", 1)
    data = metadata.encode("utf-8")
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    rows = list(csv.reader(io.StringIO(original.read(record_name).decode("utf-8"))))
    [metadata_row] = [row for row in rows if row[0] == metadata_name]
    metadata_row[1:] = [f"sha256={digest}", str(len(data))]
    record = io.StringIO()
    csv.writer(record, lineterminator="\n").writerows(rows)
    changes = {metadata_name: data, record_name: record.getvalue().encode("utf-8")}
    with ZipFile(temporary, "w") as adapted:
        for member in original.infolist():
            payload = changes.get(member.filename)
            adapted.writestr(member, original.read(member) if payload is None else payload)
temporary.replace(output)
print(f"Adapted wheel sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")
PY

if [[ "$mode" == --prepare-only ]]; then
  exit 0
fi
if [[ "$(uname -s)/$(uname -m)" != Linux/x86_64 ]]; then
  printf 'This wheel requires Linux x86_64 and CPython 3.10.\n' >&2
  exit 2
fi

uv_path=${K2_UV:-}
if [[ -z "$uv_path" && -x "$PWD/tooling-env/bin/uv" ]]; then
  uv_path="$PWD/tooling-env/bin/uv"
fi
uv_path=${uv_path:-uv}
venv="$PWD/serving-env"
if [[ ! -x "$venv/bin/python" ]]; then
  "$uv_path" --no-config venv --python "${K2_SERVING_PYTHON:-3.10}" "$venv"
fi
"$venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
wheelhouse=${K2_SGL_WHEELHOUSE:-}
if [[ -n "$wheelhouse" && ! -d "$wheelhouse" ]]; then
  printf 'Missing wheelhouse directory: %s\n' "$wheelhouse" >&2
  exit 2
fi
cuda_wheels=()
while read -r requirement file digest; do
  if [[ -n "$wheelhouse" && -f "$wheelhouse/$file" ]]; then
    wheel_path=$(cd "$wheelhouse" && printf '%s/%s\n' "$PWD" "$file")
    printf '%s  %s\n' "$digest" "$wheel_path" | sha256sum --check -
    cuda_wheels+=("$wheel_path")
  else
    cuda_wheels+=("$requirement")
  fi
done <<'WHEELS'
sglang-kernel==0.4.6.post1+cu129 sglang_kernel-0.4.6.post1+cu129-cp310-abi3-manylinux2014_x86_64.whl 9d400246b3f2512e2c33611e1bb6a2f252c499c5019e9f331f9c9ee215be95ab
sgl-deep-ep==0.1.2+cu129 sgl_deep_ep-0.1.2+cu129-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl 03b33f76994ff7efac255a188e6582210372a5aa6a865d97d6c98d957baf90af
sgl-deep-gemm==0.1.7+cu129 sgl_deep_gemm-0.1.7+cu129-py3-none-manylinux2014_x86_64.whl 80e988147f773f4490ac443775480a56d98ec9147b393623c9ce4bf03a0e03c5
nvidia-cublas-cu12==12.9.1.4 nvidia_cublas_cu12-12.9.1.4-py3-none-manylinux_2_27_x86_64.whl 453611eb21a7c1f2c2156ed9f3a45b691deda0440ec550860290dc901af5b4c2
WHEELS
# cuDNN frontend 1.29+ unconditionally pulls the CUDA 13 CUTLASS extra.
"$uv_path" --no-config pip install --python "$venv/bin/python" \
  --index-url "$pypi_index" --extra-index-url "$torch_index" --extra-index-url "$wheel_index" \
  --index-strategy unsafe-best-match --prerelease allow \
  "$patched_wheel" \
  'torch==2.13.0+cu129' 'torchvision==0.28.0+cu129' 'torchaudio==2.11.0+cu129' \
  'nvidia-cudnn-frontend==1.28.0' "${cuda_wheels[@]}"
"$uv_path" --no-config pip check --python "$venv/bin/python"
"$venv/bin/python" - <<'PY'
from importlib.metadata import version

import torch

if torch.version.cuda != "12.9":
    raise RuntimeError(f"Expected CUDA 12.9 Torch, found {torch.version.cuda}")
tensor = torch.ones(64, device="cuda", dtype=torch.bfloat16)
assert tensor.sum().item() == 64
import sgl_kernel
import sglang

print(f"SGLang {version('sglang')}; Torch {torch.__version__}; CUDA {torch.version.cuda}; {torch.cuda.get_device_name()}")
PY
"$uv_path" --no-config pip freeze --python "$venv/bin/python" > "$PWD/serving-env.freeze.txt"

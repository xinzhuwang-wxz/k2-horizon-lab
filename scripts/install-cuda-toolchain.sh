#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
cd "$lab_dir"
base_url=https://developer.download.nvidia.com/compute/cuda/redist
mkdir -p downloads/cuda12.8 cuda12.8
while read -r path checksum; do
  filename="downloads/cuda12.8/${path##*/}"
  if [[ ! -f "$filename" ]]; then
    curl -fsSL --retry 3 --connect-timeout 10 "$base_url/$path" -o "$filename.part"
    mv "$filename.part" "$filename"
  fi
  printf '%s  %s\n' "$checksum" "$filename" | sha256sum --check -
  tar -xJf "$filename" --strip-components=1 -C cuda12.8 --exclude='*/LICENSE'
done <<'MANIFEST'
cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz 9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz 8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz 0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b
MANIFEST
cuda12.8/bin/nvcc --version

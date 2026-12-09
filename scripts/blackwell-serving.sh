#!/usr/bin/env bash
set -euo pipefail

lab_dir=${1:?Pass the remote lab directory}
phase=${2:?Pass install, serve, bench or fetch-official-ranges}
cd "$lab_dir"
base_python=${K2_SERVING_PYTHON:-/root/miniconda3/bin/python}
venv="$PWD/serving-env"
log_dir="$PWD/logs"
cache="$PWD/downloads/sglang-v1"
index_url=${K2_SERVING_INDEX:-https://pypi.org/simple}
wheel_origin=${K2_SERVING_WHEEL_ORIGIN:-https://files.pythonhosted.org}
mkdir -p "$log_dir" "$cache" "$PWD/tmp/serving"
export CUDA_VISIBLE_DEVICES=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH="$CUDA_HOME/bin:$venv/bin:$PATH"
export UV_CACHE_DIR="$PWD/cache/serving-uv"
export TMPDIR="$PWD/tmp/serving"

case "$phase" in
  install)
    wheel=sglang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl
    digest=b4a3d63c0ec9ff3fe67bcf3f2cdf981e310ee31204ecf16c356a4b8b8412f47c
    if [[ ! -f "$cache/$wheel" ]]; then
      curl -fLSs --retry 3 --connect-timeout 10 -C - \
        "$wheel_origin/packages/d4/6c/ec65f3bb23108dc8a800f0d141be48aec0faf53b6f0ccd4539121428a7a7/$wheel" \
        -o "$cache/$wheel.part"
      printf '%s  %s\n' "$digest" "$cache/$wheel.part" | sha256sum --check -
      mv "$cache/$wheel.part" "$cache/$wheel"
    fi
    printf '%s  %s\n' "$digest" "$cache/$wheel" | sha256sum --check -
    if [[ ! -x "$venv/bin/python" ]]; then
      "$base_python" -m venv "$venv"
    fi
    if [[ ! -x "$venv/bin/uv" ]]; then
      uv_wheel="$cache/uv-0.13.13-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
      if [[ -f "$uv_wheel" ]]; then
        printf '%s  %s\n' 282acd989aab172885143c209d8ecf3b5cce1d38a8756f243567853039f26dde "$uv_wheel" | sha256sum --check -
        "$venv/bin/python" -m pip install --no-index "$uv_wheel"
      else
        "$venv/bin/python" -m pip install --index-url "$index_url" uv==0.13.13
      fi
    fi
    indexes=(--index-url "$index_url")
    if [[ "$index_url" != https://pypi.org/simple && "${K2_SERVING_PYPI_FALLBACK:-1}" == 1 ]]; then
      indexes+=(--extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match)
    fi
    constraint=()
    if [[ -n "${K2_SERVING_LOCK:-}" ]]; then
      constraint=(--constraint "$K2_SERVING_LOCK")
    fi
    staged_wheels=()
    while read -r digest wheel_file; do
      staged="$cache/$wheel_file"
      if [[ -f "$staged" ]]; then
        printf '%s  %s\n' "$digest" "$staged" | sha256sum --check -
        staged_wheels+=("$staged")
      fi
    done <<'WHEELS'
71f181cd810e90f9b6023b01186fe82d13d65f0ec098581ee201d39fad769e4b nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_x86_64.whl
0a759da5dea5c0ea10fd307de75cdeb59e7ea4fcb8add0924859b944babf1112 nvidia_cusolver-12.0.4.66-py3-none-manylinux_2_27_x86_64.whl
WHEELS
    "$venv/bin/uv" --no-config pip install "${indexes[@]}" "${constraint[@]}" \
      --python "$venv/bin/python" "$cache/$wheel" 'aiohttp<4' ninja==1.13.2 "${staged_wheels[@]}"
    "$venv/bin/uv" --no-config pip check --python "$venv/bin/python"
    "$venv/bin/uv" --no-config pip freeze --python "$venv/bin/python" > "$log_dir/blackwell-serving-env.freeze.txt"
    "$venv/bin/python" - <<'PY'
import importlib.metadata
import json
import torch

assert torch.cuda.device_count() == 1
device = torch.cuda.get_device_name()
assert "Blackwell" in device, device
x = torch.ones((64, 64), dtype=torch.bfloat16, device="cuda")
assert (x @ x)[0, 0].item() == 64
print(json.dumps({
    "sglang": importlib.metadata.version("sglang"),
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "device": device,
    "compute_capability": torch.cuda.get_device_capability(),
    "bf16_matmul_result": 64,
}))
PY
    ;;
  serve)
    role=${3:?Pass official or an exported checkpoint relative to the lab root}
    backend=${4:-triton}
    port=${5:-30100}
    [[ "$role" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]
    model_dir="$PWD/models/$role"
    parser=()
    override=()
    case "$role" in
      official)
        context_length=${K2_SERVING_CONTEXT_LENGTH:-4096}
        name=k2-official
        parser=(--reasoning-parser k2_horizon)
        printf '%s  %s\n' 6392cc67c8dcc7aef1575f94ecdf3c7113b7d0e8f4e7058c4c3c74d4d876c365 \
          "$model_dir/model-00000-of-00001.safetensors" | sha256sum --check -
        ;;
      *)
        context_length=${K2_SERVING_CONTEXT_LENGTH:-2048}
        name=k2-trained
        case "$role" in
          gpu0-swift-pilot-hf) name=k2-swift-pilot ;;
          gpu0-fa4-baseline-hf) name=k2-fa4-baseline ;;
        esac
        test -s "$model_dir/model.safetensors.index.json"
        (cd "$model_dir" && sha256sum --check --strict SHA256SUMS)
        rope_override=$("$base_python" -c 'import json, sys; c=json.load(open(sys.argv[1])); print(json.dumps({"rope_head_dim":c["head_dim"]}) if c.get("rope_head_dim") is None and "K2HorizonForCausalLM" in c.get("architectures", []) else "")' "$model_dir/config.json")
        if [[ -n "$rope_override" ]]; then
          override=(--json-model-override-args "$rope_override")
        fi
        ;;
    esac
    test -s "$model_dir/config.json"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    exec "$venv/bin/sglang" serve \
      --model-path "$model_dir" --served-model-name "$name" --host 127.0.0.1 --port "$port" \
      --tp 1 --dtype bfloat16 --context-length "$context_length" --attention-backend "$backend" \
      --sampling-backend pytorch --mem-fraction-static 0.60 \
      --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
      "${parser[@]}" "${override[@]}"
    ;;
  bench)
    port=${3:-30100}
    name=${4:-k2-official}
    backend=${5:?Pass the server backend}
    "$venv/bin/python" - "$port" "$name" "$backend" <<'PYBENCH'
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from statistics import median
import sys
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

port, model, backend = sys.argv[1:]
endpoint = f"http://127.0.0.1:{port}"
url = endpoint + "/v1/completions"
# Both endpoints are loopback; avoid forwarding requests to a host-configured proxy.
opener = build_opener(ProxyHandler({}))
with opener.open(endpoint + "/server_info", timeout=30) as response:
    server = json.load(response)
assert server["attention_backend"] == backend, server["attention_backend"]
input_tokens, output_tokens = 512, 32

def run_request(index):
    # Each prompt starts with a different token, so measurements do not
    # benefit from a cached prefix from another measured request.
    tokens = [7000 + index] + [1000 + (index * 47 + i * 71) % 5000 for i in range(input_tokens - 1)]
    body = {
        "model": model, "prompt": tokens, "temperature": 0,
        "seed": 42, "max_tokens": output_tokens, "ignore_eos": True,
        "stream": True, "stream_options": {"include_usage": True},
    }
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start, first, done = perf_counter(), None, False
    usage, pieces, finish_reason = None, [], None
    with opener.open(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                chunk = choice.get("text") or ""
                if chunk and first is None:
                    first = perf_counter()
                pieces.append(chunk)
                finish_reason = choice.get("finish_reason") or finish_reason
    elapsed = perf_counter() - start
    assert done and first is not None and usage, (done, first, usage)
    assert usage["prompt_tokens"] == input_tokens and usage["completion_tokens"] == output_tokens, usage
    return {
        "index": index,
        "elapsed_seconds": elapsed,
        "ttft_seconds": first - start,
        "output_sha256": hashlib.sha256("".join(pieces).encode()).hexdigest(),
        "finish_reason": finish_reason,
    }

def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]

def run_round(concurrency, offset, count):
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(run_request, range(offset, offset + count)))
    wall = perf_counter() - start
    return {
        "concurrency": concurrency,
        "wall_seconds": wall,
        "output_tokens_per_second": count * output_tokens / wall,
        "median_ttft_seconds": median(row["ttft_seconds"] for row in rows),
        "p95_ttft_seconds": percentile([row["ttft_seconds"] for row in rows], 0.95),
        "requests": rows,
    }

# Warm independently per backend. Warmup prompts use non-overlapping IDs.
run_round(1, 0, 2)
run_round(4, 3, 4)
rounds = []
for trial in range(3):
    rounds += [run_round(1, 100 + trial * 64, 4), run_round(4, 124 + trial * 64, 8)]
print(json.dumps({
    "protocol": "blackwell-fixed-token-sdk-free-sse-v1", "model": model, "attention_backend": backend,
    "server": {field: server.get(field) for field in
               ("version", "dtype", "context_length", "sampling_backend", "disable_radix_cache",
                "decode_attention_backend", "prefill_attention_backend")},
    "input_tokens_per_request": input_tokens, "output_tokens_per_request": output_tokens,
    "seed": 42, "temperature": 0, "warmup_requests": 6,
    "scope": "Loopback HTTP synthetic token-ID workload; TTFT is first nonempty text event, not kernel time.",
    "rounds": rounds,
}, indent=2))
PYBENCH
    ;;
  fetch-official-ranges)
    "$base_python" - <<'PYRANGES'
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter, sleep

revision = "6b4f28e81b8a77c8b44465a93a452eea198d4ceb"
name = "model-00000-of-00001.safetensors"
expected_size = 2156600968
expected_sha256 = "6392cc67c8dcc7aef1575f94ecdf3c7113b7d0e8f4e7058c4c3c74d4d876c365"
url = f"https://hf-mirror.com/IFM/K2-Horizon-0.9B/resolve/{revision}/{name}"
work = Path("downloads/blackwell-official-ranges")
final = Path("models/official") / name
work.mkdir(parents=True, exist_ok=True)
final.parent.mkdir(parents=True, exist_ok=True)
chunk = 96 * 1024 * 1024
ranges = [(offset, min(offset + chunk, expected_size)) for offset in range(0, expected_size, chunk)]
workers = int(os.environ.get("K2_OFFICIAL_DOWNLOAD_JOBS", "16"))
begin = perf_counter()

def run_range(bounds):
    start, end = bounds
    part = work / str(start)
    data = work / f"{start}.receiving"
    headers = work / f"{start}.headers"
    stalled = 0
    while not final.exists():
        prior_size = part.stat().st_size if part.exists() else 0
        if prior_size == end - start:
            return part
        assert prior_size < end - start, (start, prior_size)
        before = start + prior_size
        data.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        command = ["curl", "-fLSs", "--range", f"{before}-{end-1}", "--connect-timeout", "12",
                   "--speed-limit", "1024", "--speed-time", "25", "--max-time", "120",
                   "--dump-header", str(headers), "-o", str(data), url]
        subprocess.run(command, capture_output=True)
        response = headers.read_text(errors="replace") if headers.exists() else ""
        headers.unlink(missing_ok=True)
        blocks = [b.splitlines() for b in response.split("\n\n") if b.startswith("HTTP/")]
        status = blocks[-1][0].split()[1] if blocks else "000"
        fields = {}
        for line in blocks[-1][1:] if blocks else ():
            key, sep, value = line.partition(":")
            if sep:
                fields[key.lower()] = value.strip()
        content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", fields.get("content-range", ""))
        received = data.stat().st_size if data.exists() else 0
        if status == "206" and content_range:
            first, last, size = map(int, content_range.groups())
            if first == before and before <= last < end and size == expected_size and 0 < received <= last-first+1:
                with part.open("ab") as target, data.open("rb") as source:
                    shutil.copyfileobj(source, target, 2**20)
                print(f"range={start}-{end-1} retained={part.stat().st_size}/{end-start}", flush=True)
                stalled = 0
                data.unlink()
                continue
        data.unlink(missing_ok=True)
        stalled += 1
        if stalled == 6:
            raise RuntimeError(f"Range {bounds} stopped progressing (last status HTTP {status})")
        backoff = fields.get("retry-after", "")
        sleep(int(backoff) if status == "429" and backoff.isdecimal() else min(2**stalled, 30))
    return None

if final.exists():
    raise SystemExit("Official checkpoint already installed by a verified transfer")
with ThreadPoolExecutor(max_workers=workers) as pool:
    parts = list(pool.map(run_range, ranges))
if final.exists():
    raise SystemExit("Another verified transfer finished first")
temporary = work / "assembled"
hasher = hashlib.sha256()
with temporary.open("wb") as destination:
    for part in parts:
        assert part is not None
        with part.open("rb") as source:
            while value := source.read(4 * 1024 * 1024):
                destination.write(value)
                hasher.update(value)
assert temporary.stat().st_size == expected_size
assert hasher.hexdigest() == expected_sha256
if not final.exists():
    temporary.replace(final)
else:
    temporary.unlink()
print(f"verified_sha256={expected_sha256} bytes={expected_size} seconds={perf_counter()-begin:.3f}")
PYRANGES
    ;;
  *)
    printf 'Expected install, serve, bench or fetch-official-ranges, got %s\n' "$phase" >&2
    exit 2
    ;;
esac

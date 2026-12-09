#!/usr/bin/env python3
"""Fetch only the pinned K2 0.9B merge inputs, checking every payload."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath
import subprocess
import time
import urllib.parse

REVISIONS = ("rl_code2", "rl_if", "rl_stem", "rl_rl-merged")
METADATA = {
    "LICENSE", "chat_template.jinja", "config.json", "generation_config.json",
    "merge_manifest.json", "model.safetensors.index.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
}


def checksum(path, info):
    sha256 = info.get("upstream_payload_sha256")
    if path.stat().st_size != info["size_bytes"]:
        return False
    hash_ = hashlib.sha256() if sha256 else hashlib.sha1()
    if not sha256:
        hash_.update(f"blob {info['size_bytes']}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(2**20):
            hash_.update(block)
    return hash_.hexdigest() == (sha256 or info["git_blob_id"])


def fetch(host, output, revision, file):
    ref_name, commit = revision["revision_name"], revision["commit"]
    relative = PurePosixPath(file["path"])
    if relative.is_absolute() or len(relative.parts) != 1:
        raise ValueError(f"Unexpected merge file path: {relative}")
    target = output / f"merge-{ref_name}" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if not checksum(target, file):
            raise ValueError(f"Existing file failed checksum: {target.name}")
        return
    part = target.with_suffix(target.suffix + ".part")
    if part.exists() and part.stat().st_size >= file["size_bytes"] and not checksum(part, file):
        part.unlink()
    url = f"{host}/IFM/K2-Horizon-0.9B/resolve/{commit}/{urllib.parse.quote(str(relative))}"
    stalled = 0
    received = target.with_suffix(target.suffix + ".receiving")
    while not part.exists() or part.stat().st_size < file["size_bytes"]:
        before = part.stat().st_size if part.exists() else 0
        # Store network bytes separately: a failed redirect or a server that
        # ignores Range must never truncate the checkpoint prefix on disk.
        received.unlink(missing_ok=True)
        result = subprocess.run([
            "curl", "-fsSL", "--range", f"{before}-", "--connect-timeout", "15",
            "--speed-limit", "1024", "--speed-time", "25", "-o", str(received),
            "--dump-header", "-", url,
        ], capture_output=True, text=True, check=False)
        expected = file["size_bytes"]
        responses = [block for block in result.stdout.split("\n\n") if block.startswith("HTTP/")]
        last_response = responses[-1].splitlines() if responses else ["HTTP/0 000"]
        status = last_response[0].split()[1]
        headers = {}
        for line in last_response[1:]:
            key, sep, value = line.partition(":")
            if sep:
                headers[key.lower()] = value.strip()
        content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("content-range", ""))
        size = received.stat().st_size if received.exists() else 0
        if status == "206" and content_range:
            start, stop, total = map(int, content_range.groups())
            valid = before == start <= stop < total == expected and 0 < size <= stop - start + 1
        else:
            valid = before == 0 and status == "200" and 0 < size <= expected
        if valid:
            with part.open("ab") as merged, received.open("rb") as stream:
                shutil.copyfileobj(stream, merged, 2**20)
        received.unlink(missing_ok=True)
        after = part.stat().st_size if part.exists() else 0
        if after < expected:
            print(f"retry {ref_name}/{relative}: {after}/{expected} bytes (HTTP {status or '000'})", flush=True)
        stalled = 0 if after > before else stalled + 1
        if stalled >= 6:
            raise ValueError(f"No download progress for {ref_name}/{relative}")
        if after < expected:
            time.sleep(min(stalled + 1, 6))
    if not checksum(part, file):
        raise ValueError(f"Downloaded file failed checksum: {ref_name}/{relative}")
    part.replace(target)
    print(f"verified {ref_name}/{relative} ({file['size_bytes']} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host", choices=("https://huggingface.co", "https://hf-mirror.com"),
                        default="https://huggingface.co")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    parser.add_argument("--only", nargs="+", choices=REVISIONS, default=REVISIONS)
    args = parser.parse_args()

    lookup = {r["revision_name"]: r for r in json.loads(args.manifest.read_text())["revisions"]}
    jobs = []
    for name in args.only:
        revision = lookup[name]
        files = [
            file for file in revision["files"]
            if file["path"].endswith((".safetensors", ".py")) or file["path"] in METADATA
        ]
        if not any(file["path"].endswith(".safetensors") for file in files):
            raise ValueError(f"Missing safetensors shards for {name}")
        jobs.extend((revision, file) for file in files)

    # Queue largest files first, with at least the three expert shards starting
    # together. Independent atomic .part files support restarting failed jobs.
    jobs.sort(key=lambda job: -job[1]["size_bytes"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = [executor.submit(fetch, args.host, args.output, revision, file) for revision, file in jobs]
        failed = False
        for case in concurrent.futures.as_completed(pending):
            try:
                case.result()
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"merge artifact download failed: {error}", flush=True)
                failed = True
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Relay checksum-pinned public HF artifacts through a faster local CDN route."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
from threading import Lock
from urllib.parse import quote, urlsplit

REVISIONS = ("main", "rl_code2", "rl_if", "rl_stem", "rl_rl-merged")
METADATA = {
    "LICENSE", "chat_template.jinja", "config.json", "generation_config.json",
    "merge_manifest.json", "model.safetensors.index.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
}


def invoke(args, *, payload=None):
    # Avoid echoing CDN capability URLs or full response headers on failures.
    run = subprocess.run(args, input=payload, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"{args[0]} failed with exit status {run.returncode}")
    return run.stdout


def file_digest(path, algorithm="sha256", prefix=b""):
    digest = hashlib.new(algorithm, prefix)
    with path.open("rb") as stream:
        while chunk := stream.read(2**20):
            digest.update(chunk)
    return digest.hexdigest()


class Relay:
    def __init__(self, args):
        options = ["-o", "BatchMode=yes", "-o", "ControlMaster=no", "-o", "ConnectTimeout=8"]
        invoke(["ssh", "-S", str(args.control_socket), "-p", str(args.port), "-O", "check", args.remote])
        self.ssh = ["ssh", *options, "-S", str(args.control_socket), "-p", str(args.port), args.remote]
        self.scp = [
            "scp", "-q", *options, "-o", f"ControlPath={args.control_socket}",
            "-P", str(args.port),
        ]
        self.ssh_slot = Lock()
        self.remote = args.remote
        self.destination = args.remote_root.rstrip("/")
        self.proxy = args.proxy
        self.chunk_size = args.chunk_mib * 2**20
        self.workers = args.workers

    def remote_command(self, command):
        with self.ssh_slot:
            return invoke([*self.ssh, command])

    def upload(self, local, remote):
        with self.ssh_slot:
            invoke([*self.scp, str(local), f"{self.remote}:{remote}"])

    def is_ready(self, path, size, digest):
        return self.remote_command(
            f'if [ -f {shlex.quote(path)} ] && '
            f'[ "$(stat -c %s {shlex.quote(path)})" = {size} ] && '
            f'printf "%s  %s\\n" {digest} {shlex.quote(path)} | sha256sum -c - >/dev/null; '
            "then printf ready; fi"
        ) == "ready"

    def download_piece(self, url, total, start, end, local):
        # The resolver provides the authenticated CDN URL through the local proxy.
        # Fetch the range on the direct route and verify its exact interval.
        if any(c in url for c in ('"', "\\", "\r", "\n")):
            raise ValueError("Unsupported characters in CDN URL")
        response = invoke([
            "curl", "--config", "-", "--noproxy", "*", "-fsSL",
            "--retry", "3", "--connect-timeout", "8", "--max-time", "180",
            "--range", f"{start}-{end}", "--dump-header", "-", "-o", str(local),
        ], payload=f'url = "{url}"\n')
        last = [block for block in response.split("\n\n") if block.startswith("HTTP/")][-1]
        got = re.search(r"(?mi)^content-range:\s*bytes (\d+)-(\d+)/(\d+)\s*$", last)
        if not got or tuple(map(int, got.groups())) != (start, end, total):
            raise ValueError(f"Wrong CDN byte interval for {start}-{end}")
        if local.stat().st_size != end - start + 1:
            raise ValueError("Range byte count mismatch")

    def stage_piece(self, url, parts, total, index):
        start = index * self.chunk_size
        end = min(start + self.chunk_size, total) - 1
        name = f"{index:06d}"
        final = f"{parts}/{name}"
        # The whole reconstructed shard is checked against its upstream SHA-256.
        # Existing pieces are reused only if the matching saved piece hash verifies.
        if self.remote_command(
            f'cd {shlex.quote(parts)} && '
            f'if [ -f {name}.sha256 ] && [ -f {name} ] && '
            f'[ "$(stat -c %s {name})" = {end - start + 1} ] && '
            f"sha256sum -c {name}.sha256 >/dev/null 2>&1; then printf ready; fi"
        ) == "ready":
            return name
        with tempfile.TemporaryDirectory(prefix="k2-merge-piece-") as directory:
            local = Path(directory) / name
            self.download_piece(url, total, start, end, local)
            sha = file_digest(local)
            self.upload(local, final + ".incoming")
        self.remote_command(
            f'cd {shlex.quote(parts)} && '
            f'printf "%s  %s\\n" {sha} {name}.incoming | sha256sum -c - >/dev/null && '
            f'mv {name}.incoming {name} && '
            f'printf "%s  %s\\n" {sha} {name} > {name}.sha256'
        )
        print(f"relay verified part {index + 1}/{(total + self.chunk_size - 1)//self.chunk_size}", flush=True)
        return name

    def receive_weight(self, url, target, size, digest):
        if self.is_ready(target, size, digest):
            return
        cdn = invoke([
            "curl", "--proxy", self.proxy, "-fsS", "--connect-timeout", "6",
            "--max-time", "20", "--retry", "2", "-o", "/dev/null",
            "-w", "%{redirect_url}", url,
        ])
        parsed = urlsplit(cdn)
        if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith(".hf.co"):
            raise ValueError("HF resolver did not return a recognized CDN URL")
        parts = target + f".relay-{self.chunk_size}"
        self.remote_command(f"mkdir -p {shlex.quote(parts)}")
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            order = list(pool.map(
                lambda index: self.stage_piece(cdn, parts, size, index),
                range((size + self.chunk_size - 1) // self.chunk_size),
            ))
        piece_paths = " ".join(shlex.quote(parts + "/" + name) for name in order)
        assembling = target + ".assembling"
        self.remote_command(
            f'cat {piece_paths} > {shlex.quote(assembling)} && '
            f'printf "%s  %s\\n" {digest} {shlex.quote(assembling)} | sha256sum -c - >/dev/null && '
            f'mv {shlex.quote(assembling)} {shlex.quote(target)}'
        )
        # Remove only our per-piece files after the target's full hash verifies.
        cleanup = " ".join(shlex.quote(parts + "/" + name + suffix) for name in order for suffix in ("", ".sha256"))
        self.remote_command(f"rm {cleanup} && rmdir {shlex.quote(parts)}")

    def receive_metadata(self, url, target, file):
        size = file["size_bytes"]
        with tempfile.TemporaryDirectory(prefix="k2-merge-meta-") as directory:
            local = Path(directory) / "metadata"
            invoke([
                "curl", "--proxy", self.proxy, "-fsSL", "--retry", "3",
                "--connect-timeout", "8", "--max-time", "90", "-o", str(local), url,
            ])
            sha = file_digest(local, "sha1", f"blob {size}\0".encode())
            if local.stat().st_size != size or sha != file["git_blob_id"]:
                raise ValueError(f"Git metadata blob mismatch: {target.rsplit('/', 1)[-1]}")
            payload = file_digest(local)
            self.upload(local, target + ".relaying")
        self.remote_command(
            f'printf "%s  %s\\n" {payload} {shlex.quote(target + ".relaying")} | sha256sum -c - >/dev/null && '
            f'mv {shlex.quote(target + ".relaying")} {shlex.quote(target)}'
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--control-socket", type=Path, required=True)
    parser.add_argument("--remote", required=True, help="Use an already-authorized SSH alias or user@host.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--remote-root", required=True, help="Absolute model destination.")
    parser.add_argument("--proxy", default="http://127.0.0.1:10822")
    parser.add_argument("--only", nargs="+", choices=REVISIONS,
                        default=("rl_code2", "rl_if", "rl_stem"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--chunk-mib", type=int, choices=(16, 32, 64, 128), default=64)
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9._@-]+", args.remote)
        or args.remote.startswith("-")
        or not re.fullmatch(r"/[A-Za-z0-9_./-]+", args.remote_root)
    ):
        parser.error("expected a safe SSH alias and a simple absolute destination")
    manifest = {item["revision_name"]: item for item in json.loads(args.manifest.read_text())["revisions"]}
    relay = Relay(args)
    for name in args.only:
        version = manifest[name]
        folder_name = "official" if name == "main" else f"merge-{name}"
        directory = f"{relay.destination}/{folder_name}"
        relay.remote_command(f"mkdir -p {shlex.quote(directory)}")
        files = sorted(version["files"], key=lambda item: not item["path"].endswith(".safetensors"))
        for file in files:
            filename = file["path"]
            if not (filename.endswith((".safetensors", ".py")) or filename in METADATA):
                continue
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
                raise ValueError("Expected a file at the repository root")
            target = f"{directory}/{filename}"
            url = f"https://huggingface.co/IFM/K2-Horizon-0.9B/resolve/{version['commit']}/{quote(filename)}"
            if filename.endswith(".safetensors"):
                relay.receive_weight(url, target, file["size_bytes"], file["upstream_payload_sha256"])
            else:
                relay.receive_metadata(url, target, file)
            print(f"relay verified {name}/{filename}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Restore the locked upstream checkouts for this project."""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git(*args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "upstream")
    parser.add_argument("--verify", action="store_true", help="Check the local checkouts without modifying them.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "docs/reading/evidence/upstream-lock.json").read_text())
    directory = args.directory.resolve()

    for item in manifest["repositories"]:
        path = directory / item["name"]
        new_checkout = not path.exists()
        if new_checkout:
            if args.verify:
                raise SystemExit(f"Missing checkout at {path}")
            directory.mkdir(parents=True, exist_ok=True)
            git("clone", "--no-checkout", item["url"], item["name"], cwd=directory)
            git("fetch", "origin", item["commit"], cwd=path)
            git("checkout", "--detach", item["commit"], cwd=path)
        if git("remote", "get-url", "origin", cwd=path) != item["url"]:
            raise SystemExit(f"Unexpected origin for {path}")
        if git("rev-parse", "HEAD", cwd=path) != item["commit"]:
            if args.verify or git("status", "--porcelain", cwd=path):
                raise SystemExit(f"Revision mismatch for {path}")
            git("fetch", "origin", item["commit"], cwd=path)
            git("checkout", "--detach", item["commit"], cwd=path)
        print(f"{item['name']} {item['commit']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Download a Hugging Face model snapshot to local disk.

Example:
  export HF_ENDPOINT="https://hf-mirror.com"
  python download_gemma.py \
    --repo-id google/gemma-4-31B-it \
    --local-dir /root/autodl-tmp/models/gemma-4-31b-it
"""

from __future__ import annotations

import argparse
import os
import sys

from huggingface_hub import login, snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face model to local directory for offline usage."
    )
    parser.add_argument(
        "--repo-id",
        default="google/gemma-4-31B-it",
        help="Hugging Face repo id, e.g. google/gemma-4-31B-it",
    )
    parser.add_argument(
        "--local-dir",
        default="/root/autodl-tmp/models/gemma-4-31b-it",
        help="Local target directory for downloaded files",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional HF token. If omitted, uses existing login/token env.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional cache dir. If omitted, uses HF_HOME/HF defaults.",
    )
    parser.add_argument(
        "--allow-patterns",
        nargs="*",
        default=None,
        help="Optional include patterns, e.g. '*.json' '*.safetensors'",
    )
    parser.add_argument(
        "--ignore-patterns",
        nargs="*",
        default=None,
        help="Optional exclude patterns, e.g. '*.msgpack'",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    hf_endpoint = os.environ.get("HF_ENDPOINT")
    print(f"[INFO] HF_ENDPOINT={hf_endpoint or '(default https://huggingface.co)'}")
    print(f"[INFO] Repo: {args.repo_id}")
    print(f"[INFO] Local dir: {args.local_dir}")

    # If token is explicitly provided, do an in-memory login for this process.
    if args.token:
        login(token=args.token, add_to_git_credential=False)
        print("[INFO] Logged in with provided token.")

    os.makedirs(args.local_dir, exist_ok=True)

    try:
        path = snapshot_download(
            repo_id=args.repo_id,
            local_dir=args.local_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
            cache_dir=args.cache_dir,
            allow_patterns=args.allow_patterns,
            ignore_patterns=args.ignore_patterns,
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] Download failed: {exc}", file=sys.stderr)
        print(
            "[HINT] If this is a gated model, make sure you accepted access terms "
            "and authenticated with a valid HF token.",
            file=sys.stderr,
        )
        return 1

    print("[OK] Download completed.")
    print(f"[OK] Snapshot path: {path}")
    print("")
    print("Offline load example:")
    print("from transformers import AutoProcessor, AutoModelForCausalLM")
    print(f'LOCAL_MODEL = "{args.local_dir}"')
    print("processor = AutoProcessor.from_pretrained(LOCAL_MODEL, local_files_only=True)")
    print(
        "model = AutoModelForCausalLM.from_pretrained("
        "LOCAL_MODEL, dtype='auto', device_map='auto', local_files_only=True)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

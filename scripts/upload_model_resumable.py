"""Resumable model upload with retries (HF 5xx tolerant).

  HF_TOKEN=... python scripts/upload_model_resumable.py --repo ... --files a.pt b.json --card README.md
"""
from __future__ import annotations

import argparse
import os
import time

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--card", default="")
    ap.add_argument("--retries", type=int, default=6)
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    for attempt in range(1, 11):
        try:
            api.create_repo(args.repo, repo_type="model", exist_ok=True)
            break
        except Exception as e:  # noqa: BLE001
            print("create_repo retry", attempt, type(e).__name__, str(e)[:100], flush=True)
            time.sleep(min(120, 10 * attempt))
    else:
        raise SystemExit("cannot create repo")
    remote = {}
    try:
        for item in api.list_repo_tree(args.repo, repo_type="model", recursive=True):
            if hasattr(item, "size"):
                remote[item.path] = item.size
    except Exception as e:  # noqa: BLE001
        print("tree failed:", e, flush=True)

    for path in args.files:
        name = os.path.basename(path)
        if remote.get(name) == os.path.getsize(path):
            print("skip", name, flush=True)
            continue
        for attempt in range(1, args.retries + 1):
            try:
                print(f"upload {name} try {attempt}", flush=True)
                api.upload_file(path_or_fileobj=path, path_in_repo=name,
                                repo_id=args.repo, repo_type="model")
                break
            except Exception as e:  # noqa: BLE001
                print("  fail:", type(e).__name__, str(e)[:120], flush=True)
                time.sleep(min(60, 5 * attempt))
        else:
            raise SystemExit(f"gave up on {name}")
    if args.card and os.path.exists(args.card):
        for attempt in range(1, args.retries + 1):
            try:
                api.upload_file(path_or_fileobj=args.card, path_in_repo="README.md",
                                repo_id=args.repo, repo_type="model")
                break
            except Exception as e:  # noqa: BLE001
                print("  card fail:", str(e)[:100], flush=True)
                time.sleep(10)
    print("MODEL_UPLOAD_OK", args.repo, flush=True)


if __name__ == "__main__":
    main()

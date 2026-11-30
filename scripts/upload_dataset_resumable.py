"""Resumable dataset upload that tolerates HF 5xx errors.

Skips files already present with the same size, retries each file with backoff.

  HF_TOKEN=... python scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-corpus-v3 --dir data/hf_upload_ds
"""
from __future__ import annotations

import argparse
import glob
import os
import time

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="hellorobot/zh-common-sense-corpus-v3")
    ap.add_argument("--dir", default="data/hf_upload_ds")
    ap.add_argument("--retries", type=int, default=6)
    args = ap.parse_args()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="dataset", exist_ok=True)

    remote = {}
    try:
        for item in api.list_repo_tree(args.repo, repo_type="dataset", recursive=True):
            if hasattr(item, "size"):
                remote[item.path] = item.size
    except Exception as e:  # noqa: BLE001
        print("tree listing failed, uploading all:", e, flush=True)

    files = sorted(glob.glob(os.path.join(args.dir, "*")))
    total = len(files)
    for idx, path in enumerate(files, 1):
        name = os.path.basename(path)
        size = os.path.getsize(path)
        if remote.get(name) == size:
            print(f"[{idx}/{total}] skip {name}", flush=True)
            continue
        for attempt in range(1, args.retries + 1):
            try:
                print(f"[{idx}/{total}] upload {name} ({size/1e6:.0f}MB) try {attempt}", flush=True)
                api.upload_file(path_or_fileobj=path, path_in_repo=name,
                                repo_id=args.repo, repo_type="dataset")
                break
            except Exception as e:  # noqa: BLE001
                print(f"  failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(min(60, 5 * attempt))
        else:
            raise SystemExit(f"giving up on {name}")
    print("DATASET_UPLOAD_OK", flush=True)


if __name__ == "__main__":
    main()

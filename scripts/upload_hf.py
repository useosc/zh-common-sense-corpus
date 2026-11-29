"""Upload the dataset to HuggingFace Hub.

Token is read from the HF_TOKEN environment variable only - never hard-code it
and never commit it.

  HF_TOKEN=... python scripts/upload_hf.py --repo hellorobot/zh-common-sense-corpus
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="hellorobot/zh-common-sense-corpus")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--retries", type=int, default=5)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise SystemExit("HF_TOKEN is not set")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    files = sorted(glob.glob(os.path.join(args.data, "*.parquet")))
    files += [p for p in (os.path.join(args.data, "stats.json"),) if os.path.exists(p)]

    # data card as README
    card = "docs/HF_DATASET_CARD.md" if os.path.exists("docs/HF_DATASET_CARD.md") else "README.md"

    last = None
    for attempt in range(args.retries):
        try:
            api.create_repo(args.repo, repo_type="dataset", exist_ok=True, private=False)
            for path in files:
                print("upload", path, flush=True)
                api.upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path),
                                repo_id=args.repo, repo_type="dataset")
            print("upload card", card, flush=True)
            api.upload_file(path_or_fileobj=card, path_in_repo="README.md",
                            repo_id=args.repo, repo_type="dataset")
            print("UPLOAD_OK", f"https://huggingface.co/datasets/{args.repo}")
            return
        except Exception as e:
            last = e
            print(f"attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(20 * (attempt + 1))
    raise SystemExit(f"upload failed after retries: {last}")


if __name__ == "__main__":
    main()

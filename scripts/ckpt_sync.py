"""Keep the newest N checkpoints locally; upload older ones to HF and delete them.

Usage:
  python scripts/ckpt_sync.py --dir checkpoints/v4_1b_local --keep 2
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env():
    for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="checkpoints/v4_1b_local")
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--repo", default="hellorobot/zh-common-sense-1b-checkpoints")
    args = ap.parse_args()
    load_env()
    d = os.path.join(ROOT, args.dir, "archive")
    files = sorted(glob.glob(os.path.join(d, "step_*.pt")))
    if not files:
        print("no archives")
        return
    keep = files[-args.keep:]
    old = files[: -args.keep]
    print(f"keep {len(keep)}, upload {len(old)}")
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("no HF_TOKEN, deleting old without backup")
        for f in old:
            os.remove(f)
        return

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="dataset", exist_ok=True, private=False)
    for f in old:
        name = os.path.basename(f)
        try:
            api.upload_file(path_or_fileobj=f, path_in_repo=f"archive/{name}",
                            repo_id=args.repo, repo_type="dataset")
            os.remove(f)
            print(f"uploaded+removed {name}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"upload failed {name}: {type(e).__name__}: {e}", flush=True)
        time.sleep(1)


if __name__ == "__main__":
    sys.exit(main())

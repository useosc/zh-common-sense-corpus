"""Upload a finished stage checkpoint to ModelScope.

Usage (on the cloud): python sft/upload_stage.py --repo hellorobot/zh-common-sense-1b-mid \
    --file checkpoints/mid_1b/best.pt --name mid_best.pt
"""
from __future__ import annotations

import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    token = ""
    for line in open(".env", encoding="utf-8"):
        if line.startswith("MODELSCOPE_API_TOKEN"):
            token = line.split("=", 1)[1].strip()
    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(token)
    try:
        api.create_dataset(args.repo, visibility=5)
    except Exception as e:  # repo may already exist
        print("create skipped:", type(e).__name__, str(e)[:120])
    api.upload_file(repo_id=args.repo, path_or_fileobj=args.file,
                    path_in_repo=args.name, repo_type="dataset")
    print("UPLOADED", args.repo, args.name, os.path.getsize(args.file))


if __name__ == "__main__":
    main()

"""Upload the finished SFT checkpoint to ModelScope (run on the cloud)."""
from __future__ import annotations

import os
import sys


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/sft_1b/best.pt"
    repo = "hellorobot/zh-common-sense-1b-sft"
    token = ""
    for line in open(".env", encoding="utf-8"):
        if line.startswith("MODELSCOPE_API_TOKEN"):
            token = line.split("=", 1)[1].strip()
    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(token)
    try:
        api.create_dataset(repo, visibility=5)  # 5 = public
        print("created", repo)
    except Exception as e:
        print("create skipped:", type(e).__name__, str(e)[:120])
    name = "sft_1b_best.pt"
    api.upload_file(repo_id=repo, path_or_fileobj=ckpt,
                    path_in_repo=name, repo_type="dataset")
    print("UPLOADED", repo, name, os.path.getsize(ckpt))


if __name__ == "__main__":
    main()

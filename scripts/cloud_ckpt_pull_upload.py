"""Pull the cloud best.pt when it changes, then upload it to HF (async, local).

The instance cannot reach huggingface.co, so local acts as relay:
  cloud --sftp--> local --hf upload--> HF
State is kept in logs/cloud_ckpt_state.json.
"""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
STATE = os.path.join(ROOT, "logs", "cloud_ckpt_state.json")
LOCAL = os.path.join(ROOT, "checkpoints", "cloud_4090d")
REPO_ID = "hellorobot/zh-common-sense-1b-checkpoints"


def load_env():
    for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main():
    load_env()
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    st = sftp.stat(REPO + "/checkpoints/v4_1b_cloud/best.pt")
    key = f"{int(st.st_mtime)}_{st.st_size}"
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if state.get("key") == key:
        print("no change")
        c.close()
        return
    os.makedirs(LOCAL, exist_ok=True)
    dst = os.path.join(LOCAL, "best.pt")
    t0 = time.time()
    sftp.get(REPO + "/checkpoints/v4_1b_cloud/best.pt", dst)
    c.close()
    print(f"downloaded {os.path.getsize(dst)/1e9:.2f}GB in {time.time()-t0:.0f}s")

    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(REPO_ID, repo_type="dataset", exist_ok=True)
    api.upload_file(path_or_fileobj=dst, path_in_repo="cloud/best.pt",
                    repo_id=REPO_ID, repo_type="dataset")
    os.remove(dst)
    json.dump({"key": key, "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(STATE, "w"))
    print("uploaded to HF")


if __name__ == "__main__":
    main()

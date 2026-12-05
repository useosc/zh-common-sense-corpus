"""Download the latest cloud best.pt to local checkpoints/cloud_4090d/."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/best.pt"
LOCAL_DIR = os.path.join(ROOT, "checkpoints", "cloud_4090d")


def main():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    st = sftp.stat(REMOTE)
    dst = os.path.join(LOCAL_DIR, "best.pt")
    t0 = time.time()
    sftp.get(REMOTE, dst)
    c.close()
    print(f"downloaded {st.st_size/1e9:.2f}GB in {time.time()-t0:.0f}s -> {dst}")


if __name__ == "__main__":
    main()

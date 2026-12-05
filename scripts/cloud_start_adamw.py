"""Upload local checkpoint + code + config, then start AdamW training on cloud."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    t0 = time.time()
    sftp.put(os.path.join(ROOT, "data", "study", "meta_full.json"), REPO + "/data/processed/v4/meta.json")
    sftp.put(os.path.join(ROOT, "train", "train.py"), REPO + "/train/train.py")
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g.toml"),
             REPO + "/configs/cloud_4090d_24g.toml")
    sftp.put(os.path.join(ROOT, "checkpoints", "v4_1b_local", "last.pt"),
             REPO + "/checkpoints/v4_1b_cloud/last.pt")
    print(f"uploaded in {time.time()-t0:.0f}s")
    cmd = (f"cd {REPO} && nohup /root/miniconda3/bin/python -u train/train.py "
           "--config configs/cloud_4090d_24g.toml --resume --max-minutes 420 "
           "> logs/cloud_train.log 2>&1 &")
    c.exec_command(cmd, timeout=15)
    time.sleep(5)
    c.close()
    print("started")


if __name__ == "__main__":
    main()

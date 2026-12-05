"""Patch cloud checkpoint metadata (step/tokens) and restart AdamW training."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"

PATCH = r'''import torch
p = "checkpoints/v4_1b_cloud/last.pt"
ck = torch.load(p, map_location="cpu", weights_only=False)
ck["step"] = 75440
ck["tokens_seen"] = 75440 * 2048
ck["optimizer_type"] = "lion"
torch.save(ck, p)
print("patched", ck["step"], ck["tokens_seen"])
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    sftp.put(os.path.join(ROOT, "train", "train.py"), REPO + "/train/train.py")
    with sftp.file("/root/autodl-tmp/patch_ckpt.py", "w") as f:
        f.write(PATCH)
    si, so, se = c.exec_command(
        "cd " + REPO + " && /root/miniconda3/bin/python /root/autodl-tmp/patch_ckpt.py", timeout=600)
    so.channel.recv_exit_status()
    print(so.read().decode()[-300:], se.read().decode()[-300:])
    c.exec_command(
        "cd " + REPO + " && setsid nohup /root/miniconda3/bin/python -u train/train.py "
        "--config configs/cloud_4090d_24g.toml --resume --max-minutes 420 "
        "> logs/cloud_train.log 2>&1 < /dev/null &", timeout=15)
    time.sleep(3)
    c.close()
    print("started")


if __name__ == "__main__":
    main()

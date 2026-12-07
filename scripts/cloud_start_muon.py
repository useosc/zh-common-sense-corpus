"""Backup current checkpoint and start Muon training (2D) + AdamW (1D)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    for local, remote in [
        ("configs/cloud_4090d_24g_muon.toml", REPO + "/configs/cloud_4090d_24g_muon.toml"),
        ("train/train.py", REPO + "/train/train.py"),
        ("train/optim.py", REPO + "/train/optim.py"),
    ]:
        sftp.put(os.path.join(ROOT, local), remote)
    # keep a snapshot of the last AdamW checkpoint before switching optimizers
    c.exec_command("cd " + REPO + " && cp checkpoints/v4_1b_cloud/last.pt "
                   "checkpoints/v4_1b_cloud/adamw_snapshot.pt && ls -l "
                   "checkpoints/v4_1b_cloud/adamw_snapshot.pt", timeout=120)
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
                   "--config configs/cloud_4090d_24g_muon.toml --resume --max-minutes 1440 "
                   "> logs/cloud_train.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("muon started")


if __name__ == "__main__":
    main()

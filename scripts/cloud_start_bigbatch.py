"""Restart AdamW from last.pt with 0.25M tokens/step (accum 80)."""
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
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g_adamw.toml"),
             REPO + "/configs/cloud_4090d_24g_adamw.toml")
    sftp.put(os.path.join(ROOT, "train", "train.py"), REPO + "/train/train.py")
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
                   "--config configs/cloud_4090d_24g_adamw.toml --resume --max-minutes 1440 "
                   "> logs/cloud_train.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("started 0.25M batch")


if __name__ == "__main__":
    main()

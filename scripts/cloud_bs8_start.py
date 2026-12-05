"""Restart cloud training with bs8 and expandable segments."""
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
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g.toml"),
             REPO + "/configs/cloud_4090d_24g.toml")
    sftp.put(os.path.join(ROOT, "train", "train.py"), REPO + "/train/train.py")
    try:
        c.exec_command("pkill -f 'train/train.py'", timeout=10)
    except Exception:
        pass
    time.sleep(2)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    cmd = ("cd " + REPO + " && "
           "setsid nohup /root/miniconda3/bin/python -u train/train.py "
           "--config configs/cloud_4090d_24g.toml --resume --max-minutes 400 "
           "> logs/cloud_train.log 2>&1 < /dev/null &")
    c.exec_command(cmd, timeout=15)
    time.sleep(3)
    c.close()
    print("started bs8")


if __name__ == "__main__":
    main()

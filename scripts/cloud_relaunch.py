"""Pull latest code on the cloud and relaunch training."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = open(os.path.join(ROOT, "configs", "cloud_4090d_24g.toml"), encoding="utf-8").read()


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    repo = "/root/autodl-tmp/zh-common-sense-corpus"
    with sftp.file(repo + "/configs/cloud_4090d_24g.toml", "w") as f:
        f.write(CFG)
    si, so, se = c.exec_command(f"cd {repo} && git pull -q 2>&1 | tail -2", timeout=120)
    print(so.read().decode()[-300:])
    si, so, se = c.exec_command(
        f"pkill -x python; sleep 2; cd {repo} && nohup /root/miniconda3/bin/python -u "
        "train/train.py --config configs/cloud_4090d_24g.toml --max-minutes 720 "
        "> logs/cloud_train.log 2>&1 & sleep 2; echo launched", timeout=30)
    so.channel.recv_exit_status()
    print("relaunched")
    c.close()


if __name__ == "__main__":
    main()

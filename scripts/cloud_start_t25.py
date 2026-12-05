"""Start training in the new py3.11/torch2.5 env with SwanLab enabled."""
from __future__ import annotations

import json
import os
import time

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
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g.toml"),
             REPO + "/configs/cloud_4090d_24g.toml")
    sftp.put(os.path.join(ROOT, "train", "train.py"), REPO + "/train/train.py")
    sftp.put(os.path.join(ROOT, "train", "data.py"), REPO + "/train/data.py")
    # write full .env (restores SWANLAB_API_KEY)
    with sftp.file(REPO + "/.env", "w") as f:
        for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                f.write(line)
    c.exec_command("pkill -f 'train/train.py'; pkill -f swan_logger.py", timeout=10)
    time.sleep(2)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    cmd = (f"cd {REPO} && setsid nohup {PY} -u train/train.py "
           "--config configs/cloud_4090d_24g.toml --resume --max-minutes 540 "
           "> logs/cloud_train.log 2>&1 < /dev/null &")
    c.exec_command(cmd, timeout=15)
    time.sleep(3)
    c.close()
    print("started in t25")


if __name__ == "__main__":
    main()

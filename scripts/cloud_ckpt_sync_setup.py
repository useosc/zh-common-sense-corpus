"""Install and start a periodic checkpoint uploader on the cloud instance."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"

CMD = (
    "pip install -q 'huggingface_hub<0.25' > /tmp/hf_install.log 2>&1; "
    "cd " + REPO + " && nohup bash -c 'while true; do "
    "/root/miniconda3/bin/python scripts/ckpt_sync.py --keep 2 "
    "--dir checkpoints/v4_1b_cloud --repo hellorobot/zh-common-sense-1b-checkpoints "
    ">> logs/ckpt_sync.log 2>&1; sleep 1800; done' > /dev/null 2>&1 &"
)


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    sftp.put(os.path.join(ROOT, "scripts", "ckpt_sync.py"), REPO + "/scripts/ckpt_sync.py")
    c.exec_command(CMD, timeout=15)
    time.sleep(5)
    c.close()
    print("ckpt sync loop started on cloud")


if __name__ == "__main__":
    main()

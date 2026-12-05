"""Run env_check.py on the cloud instance."""
from __future__ import annotations

import json
import os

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
    sftp.put(os.path.join(ROOT, "scripts", "env_check.py"), REPO + "/scripts/env_check.py")
    si, so, se = c.exec_command(
        "cd " + REPO + " && /root/miniconda3/bin/python scripts/env_check.py; echo EXIT=$?",
        timeout=120)
    so.channel.recv_exit_status()
    print(so.read().decode()[-2500:])
    print(se.read().decode()[-500:])
    c.close()


if __name__ == "__main__":
    main()

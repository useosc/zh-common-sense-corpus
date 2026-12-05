"""Fetch ModelScope best.pt on the cloud and report its step."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://modelscope.cn/datasets/hellorobot/zh-common-sense-1b-checkpoints/resolve/master/best.pt"

CODE = f'''import subprocess, torch
subprocess.run(["curl", "-sL", "--max-time", "600", "-o", "/tmp/best_ms.pt", {URL!r}], check=True)
ck = torch.load("/tmp/best_ms.pt", map_location="cpu", weights_only=False)
print("MSC_BEST_STEP", ck["step"], "TOKENS", ck.get("tokens_seen"))
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/ms_best_check.py", "w") as f:
        f.write(CODE)
    si, so, se = c.exec_command(
        "/root/miniconda3/envs/t25/bin/python /root/autodl-tmp/ms_best_check.py", timeout=900)
    so.channel.recv_exit_status()
    print(so.read().decode()[-500:])
    print("ERR", se.read().decode()[-300:])
    c.close()


if __name__ == "__main__":
    main()

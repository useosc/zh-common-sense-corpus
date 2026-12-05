"""Roll back the cloud run to best.pt and restart with 16M x4 (no doc shuffle)."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

INFO = '''import torch
p = "checkpoints/v4_1b_cloud/best.pt"
ck = torch.load(p, map_location="cpu", weights_only=False)
print("BEST", ck["step"], ck.get("tokens_seen"))
torch.save(ck, "checkpoints/v4_1b_cloud/last.pt")
print("COPIED")
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g.toml"),
             REPO + "/configs/cloud_4090d_24g.toml")
    sftp.put(os.path.join(ROOT, "train", "data.py"), REPO + "/train/data.py")
    sftp.put(os.path.join(ROOT, "train", "train.py"), REPO + "/train/train.py")
    with sftp.file("/root/autodl-tmp/rollback.py", "w") as f:
        f.write(INFO)
    si, so, se = c.exec_command("cd " + REPO + " && " + PY + " /root/autodl-tmp/rollback.py",
                                timeout=300)
    so.channel.recv_exit_status()
    print(so.read().decode()[-300:], se.read().decode()[-300:])
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
                   "--config configs/cloud_4090d_24g.toml --resume --max-minutes 230 "
                   "> logs/cloud_train.log 2>&1 < /dev/null &", timeout=10)
    time.sleep(3)
    c.close()
    print("restarted from best")


if __name__ == "__main__":
    main()

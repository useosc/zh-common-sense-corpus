"""Restore from best (177k) and start Lion training with lr 2e-5."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

RESTORE = '''import os, torch
p = "/tmp/best_ms.pt" if os.path.exists("/tmp/best_ms.pt") else "checkpoints/v4_1b_cloud/best.pt"
ck = torch.load(p, map_location="cpu", weights_only=False)
ck["best_val"] = 4.0134
torch.save(ck, "checkpoints/v4_1b_cloud/last.pt")
print("restored", ck["step"])
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g_lion.toml"),
             REPO + "/configs/cloud_4090d_24g_lion.toml")
    sftp.put(os.path.join(ROOT, "train", "train.py"), REPO + "/train/train.py")
    sftp.put(os.path.join(ROOT, "train", "data.py"), REPO + "/train/data.py")
    with sftp.file("/root/autodl-tmp/restore_best.py", "w") as f:
        f.write(RESTORE)
    si, so, se = c.exec_command("cd " + REPO + " && " + PY + " /root/autodl-tmp/restore_best.py",
                                timeout=300)
    so.channel.recv_exit_status()
    print(so.read().decode()[-200:], se.read().decode()[-200:])
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
                   "--config configs/cloud_4090d_24g_lion.toml --resume --max-minutes 600 "
                   "> logs/cloud_train.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("started lion")


if __name__ == "__main__":
    main()

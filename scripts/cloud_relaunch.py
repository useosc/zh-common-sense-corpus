"""Rewrite cloud config (bs8, no grad checkpoint) and relaunch training."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CFG = open(os.path.join(ROOT, "configs", "v4_1b_cloud.toml"), encoding="utf-8").read()
CFG = CFG.replace("batch_size = 16", "batch_size = 8")
CFG = CFG.replace("grad_checkpoint = true", "grad_checkpoint = false")
CFG = CFG.replace("eval_batches = 16", "eval_batches = 8")


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    repo = "/root/autodl-tmp/zh-common-sense-corpus"
    with sftp.file(repo + "/configs/v4_1b_cloud.toml", "w") as f:
        f.write(CFG)
    # disable swanlab on cloud (py3.8 client incompatible -> 422)
    with sftp.file(repo + "/.env", "w") as f:
        for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
            if line.startswith("SWANLAB_API_KEY"):
                continue
            f.write(line)
    si, so, se = c.exec_command(
        "pkill -x python; sleep 2; cd %s && nohup /root/miniconda3/bin/python -u "
        "train/train.py --config configs/v4_1b_cloud.toml --max-minutes 720 "
        "> logs/cloud_train.log 2>&1 & sleep 2; echo launched" % repo, timeout=30)
    so.channel.recv_exit_status()
    print("relaunched")
    c.close()


if __name__ == "__main__":
    main()

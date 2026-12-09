"""Robustly fetch the fp32 200k checkpoint, prep bf16 mid start, run mid."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

FETCH = r'''import os, subprocess, time, sys
url = ("https://modelscope.cn/datasets/hellorobot/zh-common-sense-1b-checkpoints/"
       "resolve/master/pretrain_best_200000_fp32.pt")
out = "/root/autodl-tmp/base200k.pt"
target = 3372731310
for i in range(60):
    size = os.path.getsize(out) if os.path.exists(out) else 0
    if size >= target:
        print("FETCH_OK", size)
        break
    subprocess.run(["curl", "-sL", "-C", "-", "--max-time", "180", "--retry", "2",
                    "--retry-all-errors", "-o", out, url], check=False)
else:
    size = os.path.getsize(out) if os.path.exists(out) else 0
    print("FETCH_INCOMPLETE", size)
    sys.exit(1)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/fetch200k.py", "w") as f:
        f.write(FETCH)
    _, out, err = c.exec_command(PY + " -u /root/autodl-tmp/fetch200k.py", timeout=1800)
    out.channel.recv_exit_status()
    print(out.read().decode(), err.read().decode()[-200:])
    prep = '''import torch
ck = torch.load("/root/autodl-tmp/base200k.pt", map_location="cpu", weights_only=False)
sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in ck["model"].items()}
torch.save({"model": sd, "model_cfg": ck["model_cfg"], "step": 0, "tokens_seen": 0,
            "best_val": 99.0},
           "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/mid_1b/last.pt")
print("PREP_OK")
'''
    with sftp.file("/root/autodl-tmp/prep_mid7.py", "w") as f:
        f.write(prep)
    c.exec_command("rm -rf " + REPO + "/checkpoints/mid_1b; mkdir -p " + REPO + "/checkpoints/mid_1b",
                   timeout=60)
    _, out, err = c.exec_command(PY + " /root/autodl-tmp/prep_mid7.py", timeout=900)
    out.channel.recv_exit_status()
    print(out.read().decode(), err.read().decode()[-200:])
    c.exec_command("rm -f /root/autodl-tmp/base200k.pt", timeout=60)
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
                   "--config configs/cloud_4090d_24g_mid.toml --resume --max-minutes 90 "
                   "> logs/mid_train.log 2>&1 < /dev/null &", timeout=10)
    time.sleep(45)
    _, out, _ = c.exec_command("grep -a -E 'resumed|tokens/step' " + REPO + "/logs/mid_train.log | head -2; "
                               "df -h / | tail -1", timeout=60)
    print(out.read().decode())
    c.close()


if __name__ == "__main__":
    main()

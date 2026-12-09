"""Recover pretrain 200k weights from ModelScope, prep bf16 mid start, run mid."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

FETCH = '''import torch
from modelscope.hub.api import HubApi
tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8")
       if l.startswith("MODELSCOPE_API_TOKEN")][0]
api = HubApi(); api.login(tok)
p = api.download_file
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    # download raw fp32 200k checkpoint via direct URL (fast on AutoDL)
    url = ("https://modelscope.cn/datasets/hellorobot/zh-common-sense-1b-checkpoints/"
           "resolve/master/pretrain_best_200000_fp32.pt")
    c.exec_command("cd /root/autodl-tmp && curl -sL --max-time 900 -o base200k.pt " + url,
                   timeout=1000)
    _, out, _ = c.exec_command("ls -l /root/autodl-tmp/base200k.pt; df -h / | tail -1", timeout=60)
    print(out.read().decode())
    prep = '''import torch
ck = torch.load("/root/autodl-tmp/base200k.pt", map_location="cpu", weights_only=False)
sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in ck["model"].items()}
out = {"model": sd, "model_cfg": ck["model_cfg"], "step": 0, "tokens_seen": 0, "best_val": 99.0}
torch.save(out, "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/mid_1b/last.pt")
print("PREP_OK")
'''
    with sftp.file("/root/autodl-tmp/prep_mid6.py", "w") as f:
        f.write(prep)
    c.exec_command("rm -rf " + REPO + "/checkpoints/mid_1b; mkdir -p " + REPO + "/checkpoints/mid_1b",
                   timeout=60)
    _, out, err = c.exec_command(PY + " /root/autodl-tmp/prep_mid6.py", timeout=900)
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

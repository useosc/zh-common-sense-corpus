"""Kill any trainer, reset mid start checkpoint to step 0, launch mid, verify."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

PREP = '''import torch
src = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/last.pt"
dst = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/mid_1b/last.pt"
ck = torch.load(src, map_location="cpu", weights_only=False)
ck["step"] = 0
ck["tokens_seen"] = 0
ck["best_val"] = 99.0
torch.save(ck, dst)
ck2 = torch.load(dst, map_location="cpu", weights_only=False)
print("PREP_OK step", ck2["step"], "tokens", ck2.get("tokens_seen"))
'''

START = ("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
         "--config configs/cloud_4090d_24g_mid.toml --resume --max-minutes 90 "
         "> logs/mid_train.log 2>&1 < /dev/null &")


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/prep_mid3.py", "w") as f:
        f.write(PREP)
    c.exec_command("pkill -9 -f 'train/train.py'; sleep 2", timeout=60)
    _, out, err = c.exec_command(PY + " /root/autodl-tmp/prep_mid3.py", timeout=600)
    out.channel.recv_exit_status()
    print(out.read().decode("utf-8", "ignore"), err.read().decode("utf-8", "ignore")[-200:])
    c.exec_command(START, timeout=10)
    time.sleep(45)
    _, out, _ = c.exec_command("grep -a -E 'resumed|tokens/step' " + REPO + "/logs/mid_train.log | head -3", timeout=60)
    print(out.read().decode("utf-8", "ignore"))
    c.close()


if __name__ == "__main__":
    main()

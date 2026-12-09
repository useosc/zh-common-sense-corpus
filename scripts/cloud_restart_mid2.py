"""Clean stale checkpoints, prep mid start (bf16) from pretrain best, relaunch mid."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

PREP = '''import torch
src = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/best.pt"
dst = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/mid_1b/last.pt"
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in ck["model"].items()}
out = {"model": sd, "model_cfg": ck["model_cfg"], "step": 0, "tokens_seen": 0,
       "best_val": 99.0, "optimizer_type": "AdamW"}
torch.save(out, dst)
print("PREP_OK", torch.load(dst, map_location="cpu", weights_only=False)["step"])
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/prep_mid5.py", "w") as f:
        f.write(PREP)
    c.exec_command("pkill -9 -f 'sft/train_sft.py'; pkill -9 -f 'train/train.py'; sleep 3; "
                   "cd " + REPO + " && rm -rf checkpoints/mid_1b checkpoints/sft_1b "
                   "checkpoints/sft_1b_v2 checkpoints/v4_1b_cloud/archive && "
                   "mkdir -p checkpoints/mid_1b", timeout=120)
    _, out, err = c.exec_command(PY + " /root/autodl-tmp/prep_mid5.py", timeout=900)
    out.channel.recv_exit_status()
    print(out.read().decode("utf-8", "ignore"), err.read().decode("utf-8", "ignore")[-200:])
    c.exec_command("rm -f " + REPO + "/checkpoints/v4_1b_cloud/best.pt", timeout=120)
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
                   "--config configs/cloud_4090d_24g_mid.toml --resume --max-minutes 90 "
                   "> logs/mid_train.log 2>&1 < /dev/null &", timeout=10)
    time.sleep(40)
    _, out, _ = c.exec_command("grep -a -E 'resumed|tokens/step' " + REPO + "/logs/mid_train.log | head -2; "
                               "df -h / | tail -1", timeout=60)
    print(out.read().decode("utf-8", "ignore"))
    c.close()


if __name__ == "__main__":
    main()

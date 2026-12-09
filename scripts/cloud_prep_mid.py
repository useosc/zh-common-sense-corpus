"""Reset the mid-training starting checkpoint to step 0 and launch mid training."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

PREP = '''import torch
ck = torch.load("checkpoints/v4_1b_cloud/last.pt", map_location="cpu", weights_only=False)
ck["step"] = 0
ck["tokens_seen"] = 0
ck["best_val"] = 4.0
torch.save(ck, "checkpoints/mid_1b/last.pt")
print("mid start prepared: model from step", ck.get("step"), "tokens", ck.get("tokens_seen"))
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g_mid.toml"),
             REPO + "/configs/cloud_4090d_24g_mid.toml")
    with sftp.file("/root/autodl-tmp/prep_mid.py", "w") as f:
        f.write(PREP)
    c.exec_command("pkill -f mid_then_sft.sh; rm -rf " + REPO + "/checkpoints/mid_1b; "
                   "mkdir -p " + REPO + "/checkpoints/mid_1b; "
                   "cd " + REPO + " && " + PY + " /root/autodl-tmp/prep_mid.py", timeout=300)
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u train/train.py "
                   "--config configs/cloud_4090d_24g_mid.toml --resume --max-minutes 90 "
                   "> logs/mid_train.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("mid restarted from step 0")


if __name__ == "__main__":
    main()

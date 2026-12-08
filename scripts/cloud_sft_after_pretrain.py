"""Wait for pretraining to finish, then launch SFT on the cloud."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

SCRIPT = f"""#!/bin/bash
cd {REPO}
while pgrep -f '^/root/miniconda3/envs/t25/bin/python -u train/train.py' > /dev/null; do
  sleep 60
done
sleep 30
{PY} -u sft/train_sft.py --ckpt checkpoints/v4_1b_cloud/last.pt --data data/sft_clean \\
  --out checkpoints/sft_1b --epochs 2 --bs 4 --accum 8 --lr 1e-5 --max-len 512 --dtype bf16 \\
  > logs/sft.log 2>&1
{PY} -u sft/upload_sft.py checkpoints/sft_1b/best.pt >> logs/sft_upload.log 2>&1
echo SFT_DONE >> logs/sft.log
"""


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/sft_after_pretrain.sh", "w") as f:
        f.write(SCRIPT)
    c.exec_command("chmod +x /root/autodl-tmp/sft_after_pretrain.sh; "
                   "setsid nohup /root/autodl-tmp/sft_after_pretrain.sh "
                   "> /root/autodl-tmp/sft_waiter.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("sft waiter started")


if __name__ == "__main__":
    main()

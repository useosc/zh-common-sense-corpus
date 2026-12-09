"""After continued pretraining ends: run mid-training, then SFT, then upload."""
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
# mid training starts from the pretraining last.pt
mkdir -p checkpoints/mid_1b
cp checkpoints/v4_1b_cloud/last.pt checkpoints/mid_1b/last.pt
{PY} -u train/train.py --config configs/cloud_4090d_24g_mid.toml --resume --max-minutes 600 \\
  > logs/mid_train.log 2>&1
echo MID_DONE >> logs/mid_train.log
{PY} -u sft/upload_stage.py --repo hellorobot/zh-common-sense-1b-mid --file checkpoints/mid_1b/best.pt --name mid_best.pt > logs/mid_upload.log 2>&1
# SFT from mid best
{PY} -u sft/train_sft.py --ckpt checkpoints/mid_1b/best.pt --data data/sft_clean \\
  --out checkpoints/sft_1b_v2 --epochs 3 --bs 8 --accum 8 --lr 1.5e-5 --max-len 512 \\
  --dtype bf16 --save-interval 100 > logs/sft_v2.log 2>&1
echo SFT_V2_DONE >> logs/sft_v2.log
{PY} -u sft/upload_sft.py checkpoints/sft_1b_v2/best.pt > logs/sft_v2_upload.log 2>&1
echo ALL_DONE >> logs/sft_v2.log
"""


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    sftp.put(os.path.join(ROOT, "configs", "cloud_4090d_24g_mid.toml"),
             REPO + "/configs/cloud_4090d_24g_mid.toml")
    with sftp.file("/root/autodl-tmp/mid_then_sft.sh", "w") as f:
        f.write(SCRIPT)
    c.exec_command("chmod +x /root/autodl-tmp/mid_then_sft.sh; "
                   "setsid nohup /root/autodl-tmp/mid_then_sft.sh "
                   "> /root/autodl-tmp/mid_chain.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("mid->sft chain armed")


if __name__ == "__main__":
    main()

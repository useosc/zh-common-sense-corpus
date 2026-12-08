"""Upload SFT parquet to the cloud and start SFT from the 5B checkpoint."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    c.exec_command("mkdir -p " + REPO + "/data/sft_src", timeout=30)
    for name in ("train-00000.parquet", "train-00001.parquet", "val-00000.parquet"):
        local = os.path.join(ROOT, "data", "sft_src", name)
        sftp.put(local, REPO + "/data/sft_src/" + name)
        print("uploaded", name)
    sftp.put(os.path.join(ROOT, "sft", "train_sft.py"), REPO + "/sft/train_sft.py")
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u sft/train_sft.py "
                   "--ckpt checkpoints/v4_1b_cloud/last.pt --data data/sft_src "
                   "--out checkpoints/sft_1b --epochs 2 --bs 4 --accum 8 --lr 1e-5 "
                   "--max-len 512 --dtype bf16 > logs/sft.log 2>&1 < /dev/null &",
                   timeout=10)
    c.close()
    print("sft queued")


if __name__ == "__main__":
    main()

"""Install a py3.11 + torch 2.5 environment on the cloud instance (background)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SH = r'''#!/bin/bash
set -x
CONDA=/root/miniconda3/bin/conda
PIP=/root/miniconda3/envs/t25/bin/pip

$CONDA create -y -q -n t25 python=3.11 || exit 1

# torch 2.5.1 cu121: try official index, fallback to aliyun mirror
$PIP install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 \
  || $PIP install -q torch==2.5.1 -f https://mirrors.aliyun.com/pytorch-wheels/cu121/ \
  || exit 2

$PIP install -q numpy tokenizers swanlab huggingface_hub || exit 3

/root/miniconda3/envs/t25/bin/python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
echo ENV_UPGRADE_DONE
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/upgrade_env.sh", "w") as f:
        f.write(SH)
    c.exec_command("chmod +x /root/autodl-tmp/upgrade_env.sh; "
                   "setsid nohup /root/autodl-tmp/upgrade_env.sh "
                   "> /root/autodl-tmp/env_upgrade.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("env upgrade started")


if __name__ == "__main__":
    main()

"""Install torch 2.5.1 into t25 env via aliyun pypi mirror (background)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SH = r'''#!/bin/bash
set -x
pkill -f upgrade_env.sh
pkill -f "pip install"
sleep 2
PIP=/root/miniconda3/envs/t25/bin/pip
$PIP install -q torch==2.5.1 -i https://mirrors.aliyun.com/pypi/simple/ \
    --trusted-host mirrors.aliyun.com || exit 2
$PIP install -q numpy tokenizers swanlab huggingface_hub \
    -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com || exit 3
/root/miniconda3/envs/t25/bin/python -c "import torch;print('TORCH', torch.__version__, torch.version.cuda, torch.cuda.is_available())"
echo ENV_UPGRADE_DONE
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/upgrade_env2.sh", "w") as f:
        f.write(SH)
    c.exec_command("chmod +x /root/autodl-tmp/upgrade_env2.sh; "
                   "setsid nohup /root/autodl-tmp/upgrade_env2.sh "
                   "> /root/autodl-tmp/env_upgrade2.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("started aliyun install")


if __name__ == "__main__":
    main()

"""Upload the raw fp32 200k best.pt (resumable checkpoint) to ModelScope."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

CODE = '''from modelscope.hub.api import HubApi
tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8")
       if l.startswith("MODELSCOPE_API_TOKEN")][0]
api = HubApi(); api.login(tok)
api.upload_file(repo_id="hellorobot/zh-common-sense-1b-checkpoints",
                path_or_fileobj="checkpoints/v4_1b_cloud/best.pt",
                path_in_repo="pretrain_best_200000_fp32.pt", repo_type="dataset")
print("UPLOADED_RAW", flush=True)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/upraw.py", "w") as f:
        f.write(CODE)
    c.exec_command("rm -f /root/autodl-tmp/best_200000.pt; cd " + REPO + " && setsid nohup "
                   + PY + " -u /root/autodl-tmp/upraw.py > logs/upraw.log 2>&1 < /dev/null &",
                   timeout=10)
    c.close()
    print("raw upload started")


if __name__ == "__main__":
    main()

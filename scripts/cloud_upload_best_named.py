"""Upload the current best.pt to ModelScope under an explicit step name."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = '''import os
from modelscope.hub.api import HubApi
tok = [l.split("=",1)[1].strip() for l in open("/root/autodl-tmp/zh-common-sense-corpus/.env", encoding="utf-8") if l.startswith("MODELSCOPE_API_TOKEN")][0]
api = HubApi(); api.login(tok)
api.upload_file(repo_id="hellorobot/zh-common-sense-1b-checkpoints",
                path_or_fileobj="/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/best.pt",
                path_in_repo="best_196000.pt", repo_type="dataset")
print("UPLOADED_196000")
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/ms_upload_best.py", "w") as f:
        f.write(CODE)
    c.exec_command("cd /root/autodl-tmp && setsid nohup /root/miniconda3/envs/t25/bin/python -u "
                   "ms_upload_best.py > ms_upload_best.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("upload started")


if __name__ == "__main__":
    main()

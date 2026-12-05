"""Create the ModelScope checkpoint dataset and validate upload from cloud."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = os.environ.get("MODELSCOPE_API_TOKEN", "")
REPO_ID = "hellorobot/zh-common-sense-1b-checkpoints"

CODE = f'''from modelscope.hub.api import HubApi
api = HubApi()
api.login({TOKEN!r})
try:
    api.create_dataset(dataset_name="zh-common-sense-1b-checkpoints",
                       namespace="hellorobot", visibility=5,
                       description="1B pretraining checkpoints")
    print("CREATE_OK")
except Exception as e:
    print("CREATE_ERR", type(e).__name__, str(e)[:200])
open("/tmp/ms_readme.md", "w").write("# zh-common-sense 1B checkpoints\\n")
try:
    api.upload_file(repo_id={REPO_ID!r}, path_or_fileobj="/tmp/ms_readme.md",
                    path_in_repo="README.md", repo_type="dataset")
    print("UPLOAD_OK")
except Exception as e:
    print("UPLOAD_ERR", type(e).__name__, str(e)[:300])
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/ms_setup.py", "w") as f:
        f.write(CODE)
    si, so, se = c.exec_command(
        "/root/miniconda3/envs/t25/bin/python /root/autodl-tmp/ms_setup.py", timeout=300)
    so.channel.recv_exit_status()
    print(so.read().decode()[-1000:])
    print("ERR", se.read().decode()[-500:])
    c.close()


if __name__ == "__main__":
    main()

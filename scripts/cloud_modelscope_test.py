"""Test ModelScope access from the cloud instance and create the checkpoint repo."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = os.environ.get("MODELSCOPE_API_TOKEN", "")

TEST = f'''from modelscope.hub.api import HubApi
api = HubApi()
api.login({TOKEN!r})
print("LOGIN_OK")
try:
    r = api.create_dataset("hellorobot/zh-common-sense-1b-checkpoints", visibility=5)
    print("CREATE_OK", str(r)[:200])
except Exception as e:
    print("CREATE_ERR", type(e).__name__, str(e)[:300])
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/ms_test.py", "w") as f:
        f.write(TEST)
    si, so, se = c.exec_command(
        "/root/miniconda3/envs/t25/bin/pip install -q modelscope "
        "-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com "
        ">> /root/autodl-tmp/ms_install.log 2>&1",
        timeout=900)
    so.channel.recv_exit_status()
    print("installed")
    si, so, se = c.exec_command(
        "/root/miniconda3/envs/t25/bin/python /root/autodl-tmp/ms_test.py", timeout=300)
    so.channel.recv_exit_status()
    print(so.read().decode()[-800:])
    print("ERR", se.read().decode()[-800:])
    c.close()


if __name__ == "__main__":
    main()

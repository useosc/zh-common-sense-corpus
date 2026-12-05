"""Inspect ModelScope HubApi signatures for dataset creation and upload."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CODE = '''import inspect
from modelscope.hub.api import HubApi
api = HubApi()
print("CREATE", inspect.signature(api.create_dataset))
for name in dir(api):
    if "upload" in name.lower() or "create" in name.lower():
        try:
            print(name, inspect.signature(getattr(api, name)))
        except Exception:
            print(name, "?")
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/ms_introspect.py", "w") as f:
        f.write(CODE)
    si, so, se = c.exec_command(
        "/root/miniconda3/envs/t25/bin/python /root/autodl-tmp/ms_introspect.py", timeout=120)
    so.channel.recv_exit_status()
    print(so.read().decode()[-3000:])
    c.close()


if __name__ == "__main__":
    main()

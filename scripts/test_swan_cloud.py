"""Test SwanLab init on the cloud instance (py3.8 + swanlab 0.4.10)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = '''import os, swanlab
swanlab.login(api_key=os.environ["SWANLAB_API_KEY"])
swanlab.init(project="zh-common-sense", experiment_name="compat-test")
swanlab.log({"x": 1})
swanlab.finish()
print("SWAN_OK")
'''


def main():
    key = [l.split("=", 1)[1].strip() for l in open(os.path.join(ROOT, ".env"), encoding="utf-8")
           if l.startswith("SWANLAB_API_KEY")][0]
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/test_swan.py", "w") as f:
        f.write(TEST)
    si, so, se = c.exec_command(
        'cd /root/autodl-tmp && SWANLAB_API_KEY=' + key + ' /root/miniconda3/bin/python test_swan.py',
        timeout=180)
    so.channel.recv_exit_status()
    print("OUT", so.read().decode()[-1500:])
    print("ERR", se.read().decode()[-1500:])
    c.close()


if __name__ == "__main__":
    main()

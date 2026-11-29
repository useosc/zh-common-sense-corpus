"""Upload local files to the AutoDL instance.

  python scripts/adl_put.py local_path remote_path [local2 remote2 ...]
"""
import json
import os
import sys

import paramiko

info = json.load(open("ssh_info.json"))
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(info["proxy_host"], port=info["ssh_port"], username="root",
               password=info["root_password"], timeout=30, banner_timeout=30)
sftp = client.open_sftp()
args = sys.argv[1:]
for i in range(0, len(args), 2):
    local, remote = args[i], args[i + 1]
    os.makedirs(os.path.dirname(local), exist_ok=True)
    sftp.put(local, remote)
    print("uploaded", local, "->", remote, os.path.getsize(local))
sftp.close()
client.close()

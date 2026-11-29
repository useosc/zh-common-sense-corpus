"""Download small result files from the AutoDL instance.

  python scripts/adl_get.py remote_path local_path [...]
"""
import json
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
    sftp.get(args[i], args[i + 1])
    print("downloaded", args[i], "->", args[i + 1])
sftp.close()
client.close()

"""Run a local shell script on the AutoDL instance via SFTP + bash."""
import json
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

info = json.load(open("ssh_info.json"))
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(info["proxy_host"], port=info["ssh_port"], username="root",
               password=info["root_password"], timeout=30, banner_timeout=30)

local = sys.argv[1]
remote = "/root/autodl-tmp/run_" + local.split("/")[-1].split("\\")[-1]
sftp = client.open_sftp()
sftp.put(local, remote)
sftp.close()

stdin, stdout, stderr = client.exec_command(f"bash {remote}", timeout=3600)
out = stdout.read().decode("utf-8", "replace")
err = stderr.read().decode("utf-8", "replace")
print(out)
if err.strip():
    print("STDERR:", err[-3000:])
client.close()

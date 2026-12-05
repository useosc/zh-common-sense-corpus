"""Run a shell command on the AutoDL instance."""
import json
import sys

import paramiko

info = json.load(open("ssh_info.json"))
cmd = " ".join(sys.argv[1:]) or "nvidia-smi"
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
          password=info["root_password"], timeout=30, banner_timeout=30)
si, so, se = c.exec_command(cmd, timeout=600)
out = so.read().decode("utf-8", "ignore")
err = se.read().decode("utf-8", "ignore")
print(out[-6000:])
if err.strip():
    print("[stderr]", err[-2000:])
c.close()

"""Tiny SSH helper for the AutoDL instance (paramiko).

  python scripts/adl_ssh.py "nvidia-smi; df -h /root/autodl-tmp; python -V"
"""
import json
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

info = json.load(open("ssh_info.json"))
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(info["proxy_host"], port=info["ssh_port"], username="root",
               password=info["root_password"], timeout=30, banner_timeout=30)
cmd = " ".join(sys.argv[1:]) or "echo hi"
stdin, stdout, stderr = client.exec_command(cmd, timeout=300, get_pty=False)
out = stdout.read().decode("utf-8", "replace")
err = stderr.read().decode("utf-8", "replace")
print(out)
if err.strip():
    print("STDERR:", err[-2000:])
client.close()

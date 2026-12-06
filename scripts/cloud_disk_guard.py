"""Shrink cloud checkpoints and install a disk guard loop."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"

STRIP = '''import os, torch
p = "checkpoints/v4_1b_cloud/best.pt"
ck = torch.load(p, map_location="cpu", weights_only=False)
ck.pop("optimizer", None)
torch.save(ck, p + ".new")
os.replace(p + ".new", p)
print("stripped", os.path.getsize(p))
'''

GUARD = '''import os, glob, shutil, time
BASE = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud"
while True:
    free = shutil.disk_usage("/").free / 1e9
    arch = sorted(glob.glob(BASE + "/archive/step_*.pt"))
    if free < 20 and arch:
        os.remove(arch[0])
        print(f"free={free:.1f}G removed {arch[0]}", flush=True)
    if free < 12 and arch:
        for f in arch[:-1]:
            try:
                os.remove(f)
            except OSError:
                pass
    for f in glob.glob(BASE + "/*.tmp"):
        try:
            if time.time() - os.path.getmtime(f) < 900:
                continue
            os.remove(f)
            print(f"free={free:.1f}G removed stale {f}", flush=True)
        except OSError:
            pass
    time.sleep(120)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/strip_best.py", "w") as f:
        f.write(STRIP)
    with sftp.file("/root/autodl-tmp/disk_guard.py", "w") as f:
        f.write(GUARD)
    si, so, se = c.exec_command(
        "cd " + REPO + " && /root/miniconda3/bin/python /root/autodl-tmp/strip_best.py",
        timeout=300)
    so.channel.recv_exit_status()
    print(so.read().decode()[-200:], se.read().decode()[-200:])
    c.exec_command("cd /root/autodl-tmp && setsid nohup /root/miniconda3/bin/python -u "
                   "disk_guard.py > disk_guard.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("guard started")


if __name__ == "__main__":
    main()

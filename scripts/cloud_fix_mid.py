"""Force mid_1b/last.pt to step 0 and verify before restarting mid training."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

PREP = '''import torch
src = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/last.pt"
dst = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/mid_1b/last.pt"
ck = torch.load(src, map_location="cpu", weights_only=False)
ck["step"] = 0
ck["tokens_seen"] = 0
ck["best_val"] = 99.0
torch.save(ck, dst)
ck2 = torch.load(dst, map_location="cpu", weights_only=False)
print("PREP_OK step", ck2["step"], "tokens", ck2.get("tokens_seen"))
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/prep_mid2.py", "w") as f:
        f.write(PREP)
    _, out, err = c.exec_command(PY + " /root/autodl-tmp/prep_mid2.py", timeout=600)
    out.channel.recv_exit_status()
    print(out.read().decode("utf-8", "ignore"))
    print("ERR", err.read().decode("utf-8", "ignore")[-300:])
    c.close()


if __name__ == "__main__":
    main()

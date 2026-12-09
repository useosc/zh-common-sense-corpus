"""Upload the final 200k pretrain best.pt to ModelScope as bf16 best_200000.pt."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

CODE = '''import torch, os
from modelscope.hub.api import HubApi
ck = torch.load("checkpoints/v4_1b_cloud/best.pt", map_location="cpu", weights_only=False)
sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in ck["model"].items()}
out = {"model": sd, "model_cfg": ck["model_cfg"], "step": ck["step"],
       "best_val": ck.get("best_val"), "tokens_seen": ck.get("tokens_seen")}
p = "/root/autodl-tmp/best_200000.pt"
torch.save(out, p)
print("converted", os.path.getsize(p) / 1e9, "GB step", out["step"], "val", out["best_val"], flush=True)
tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8")
       if l.startswith("MODELSCOPE_API_TOKEN")][0]
api = HubApi(); api.login(tok)
api.upload_file(repo_id="hellorobot/zh-common-sense-1b-checkpoints",
                path_or_fileobj=p, path_in_repo="best_200000.pt", repo_type="dataset")
print("UPLOADED_200000", flush=True)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/up200k.py", "w") as f:
        f.write(CODE)
    c.exec_command("cd " + REPO + " && setsid nohup " + PY + " -u /root/autodl-tmp/up200k.py "
                   "> logs/up200k.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("200k upload started")


if __name__ == "__main__":
    main()

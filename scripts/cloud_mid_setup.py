"""Upload mid-training parquet to cloud and tokenize into bins (data/processed/mid)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    c.exec_command("mkdir -p " + REPO + "/data/mid_src", timeout=30)
    src = os.path.join(ROOT, "data", "mid_src")
    for name in sorted(os.listdir(src)):
        if not name.endswith(".parquet"):
            continue
        sftp.put(os.path.join(src, name), REPO + "/data/mid_src/" + name)
        print("uploaded", name, flush=True)
    c.exec_command("cd " + REPO + " && for f in data/mid_src/*.parquet; do "
                   "b=$(basename $f); mv $f data/mid_src/part__$b 2>/dev/null; done; "
                   "ls data/mid_src | head", timeout=60)
    c.exec_command("cd " + REPO + " && " + PY + " data/scripts/tokenize_parts.py "
                   "--parts data/mid_src --out data/processed/mid --workers 12 --val-pct 1 "
                   "> logs/mid_tokenize.log 2>&1", timeout=1200)
    _, out, err = c.exec_command("tail -5 " + REPO + "/logs/mid_tokenize.log", timeout=60)
    print(out.read().decode("utf-8", "ignore"))
    c.close()


if __name__ == "__main__":
    main()

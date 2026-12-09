"""Upload filtered mid + SFT data to cloud and re-tokenize mid bins."""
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
    src = os.path.join(ROOT, "data", "mid_clean3")
    for name in sorted(os.listdir(src)):
        if name.endswith(".parquet"):
            sftp.put(os.path.join(src, name), REPO + "/data/mid_src/part__" + name)
            print("uploaded mid", name, flush=True)
    sftp.put(os.path.join(ROOT, "data", "sft_clean", "train-00000.parquet"),
             REPO + "/data/sft_clean/train-00000.parquet")
    print("uploaded sft data", flush=True)
    # clean old mid bins and stale parts, then tokenize fresh
    c.exec_command("cd " + REPO + " && rm -rf data/processed/mid; "
                   "find data/mid_src -name 'part__*' | head", timeout=60)
    c.exec_command("cd " + REPO + " && " + PY + " data/scripts/tokenize_parts.py "
                   "--parts data/mid_src --out data/processed/mid --workers 12 --val-pct 1 "
                   "> logs/mid_tokenize2.log 2>&1", timeout=1800)
    _, out, _ = c.exec_command("cat " + REPO + "/data/processed/mid/meta.json", timeout=60)
    print(out.read().decode("utf-8", "ignore"))
    c.close()


if __name__ == "__main__":
    main()

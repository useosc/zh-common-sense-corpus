"""Detect train-loss jumps in the cloud metrics and compare with restart steps."""
from __future__ import annotations

import json
import os
import sys

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/metrics.jsonl"
RESTARTS = [90000, 92000, 104000, 111000, 112000, 168000, 178000]


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file(REMOTE) as f:
        raw = f.read().decode("utf-8", "ignore")
    c.close()
    recs = [json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
    tr = [r for r in recs if not r.get("eval")]
    tr.sort(key=lambda r: r["step"])
    jumps = []
    for a, b in zip(tr, tr[1:]):
        if b["loss"] - a["loss"] > 0.35:
            jumps.append((b["step"], round(b["loss"] - a["loss"], 2), a["loss"], b["loss"]))
    print(f"train logs {len(tr)}, jumps >0.35: {len(jumps)}")
    for j in jumps[-20:]:
        near = min(RESTARTS, key=lambda s: abs(s - j[0]))
        print(f"  step {j[0]}: +{j[1]} ({j[2]}->{j[3]}), nearest restart {near} (dist {abs(near-j[0])})")


if __name__ == "__main__":
    main()

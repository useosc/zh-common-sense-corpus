"""Analyze loss/grad spikes in the cloud metrics around a given step."""
from __future__ import annotations

import json
import os
import sys

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/metrics.jsonl"


def main():
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 89000
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 90000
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
    tr = [r for r in recs if not r.get("eval") and lo <= r["step"] <= hi]
    if not tr:
        print("no records in range")
        return
    losses = [r["loss"] for r in tr]
    print(f"range {lo}-{hi}: n={len(tr)} loss min/max/mean "
          f"{min(losses):.3f}/{max(losses):.3f}/{sum(losses)/len(losses):.3f}")
    top = sorted(tr, key=lambda r: r["loss"], reverse=True)[:5]
    for r in top:
        print(f"  step {r['step']} loss {r['loss']:.3f} grad {r.get('grad_norm')} lr {r['lr']:.2e}")
    topg = sorted(tr, key=lambda r: r.get("grad_norm", 0), reverse=True)[:5]
    for r in topg:
        print(f"  grad step {r['step']} grad {r.get('grad_norm')} loss {r['loss']:.3f}")


if __name__ == "__main__":
    main()

"""Single source of truth for the current cloud run: stage, step, val, log, ETA.

Usage: python scripts/status.py [--json]
"""
from __future__ import annotations

import json
import os
import os.path as p

import paramiko

ROOT = p.dirname(p.dirname(p.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"


def ssh():
    info = json.load(open(p.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    return c


def run(c, cmd):
    _, out, err = c.exec_command(cmd, timeout=60)
    out.channel.recv_exit_status()
    return out.read().decode("utf-8", "ignore")


def main():
    c = ssh()
    pre_pid = run(c, "pgrep -f '^/root/miniconda3/envs/t25/bin/python -u train/train.py' | wc -l").strip()
    sft_pid = run(c, "pgrep -f 'sft/train_sft.py' | wc -l").strip()
    data = {
        "pretrain": {"procs": int(pre_pid)},
        "sft": {"procs": int(sft_pid)},
    }
    if int(pre_pid) > 0:
        data["pretrain"].update({
            "log": REPO + "/logs/cloud_train.log",
            "metrics": REPO + "/checkpoints/v4_1b_cloud/metrics.jsonl",
            "last": run(c, f"tail -1 {REPO}/logs/cloud_train.log").strip(),
            "last_val": run(c, f"grep -a val_loss {REPO}/checkpoints/v4_1b_cloud/metrics.jsonl | tail -1").strip(),
            "started": run(c, f"head -1 {REPO}/logs/cloud_train.log | cut -c1-19").strip(),
        })
    if int(sft_pid) > 0:
        data["sft"].update({
            "log": REPO + "/logs/sft.log",
            "metrics": REPO + "/checkpoints/sft_1b/metrics.jsonl",
            "last": run(c, f"tail -1 {REPO}/logs/sft.log").strip(),
        })
    data["gpu"] = run(c, "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader").strip()
    data["disk"] = run(c, "df -h / | tail -1").strip()
    c.close()
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Mirror the cloud run's metrics/config into SwanLab from the local machine.

The cloud instance runs Python 3.8, where the current SwanLab client cannot log.
This script pulls metrics.jsonl + config over SSH and uploads them as a SwanLab
run, appending only new steps (state kept in logs/swan_mirror_state.json).

  python scripts/swan_mirror.py
"""
from __future__ import annotations

import json
import os
import sys

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "logs", "swan_mirror_state.json")
REMOTE = "/root/autodl-tmp/zh-common-sense-corpus"


def load_env():
    for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main():
    load_env()
    key = os.environ.get("SWANLAB_API_KEY")
    if not key:
        print("no SWANLAB_API_KEY")
        return
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file(REMOTE + "/checkpoints/v4_1b_cloud/metrics.jsonl") as f:
        raw = f.read().decode("utf-8", "ignore")
    with sftp.file(REMOTE + "/configs/cloud_4090d_24g.toml") as f:
        cfg_toml = f.read().decode("utf-8", "ignore")
    c.close()

    recs = [json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
    state = {"last_step": 0, "run": None}
    if os.path.exists(STATE):
        state = json.load(open(STATE, encoding="utf-8"))
    todo = [r for r in recs if r.get("step", 0) > state.get("last_step", 0)]

    import swanlab
    swanlab.login(api_key=key)
    run_name = state.get("run") or "v4-1b-cloud"
    swanlab.init(project="zh-common-sense", experiment_name=run_name,
                 config={"train": cfg_toml, "source": "cloud-4090d"})
    for r in todo:
        step = r["step"]
        if r.get("eval"):
            swanlab.log({"val/loss": r.get("val_loss"), "val/ppl": r.get("val_ppl")}, step=step)
        else:
            swanlab.log({k: r.get(k) for k in ("loss", "lr", "grad_norm", "param_norm",
                                               "tok_per_s", "mfu", "gpu_alloc_gb", "skipped")
                         if k in r}, step=step)
    swanlab.finish()
    if todo:
        state["last_step"] = max(r["step"] for r in todo)
        state["run"] = run_name
        os.makedirs(os.path.dirname(STATE), exist_ok=True)
        json.dump(state, open(STATE, "w"))
        print(f"mirrored {len(todo)} records up to step {state['last_step']}")
    else:
        print("no new records")


if __name__ == "__main__":
    main()

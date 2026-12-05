"""Long-lived SwanLab mirror for the cloud run.

Python 3.8 on the cloud cannot talk to current SwanLab, so this local process
polls the cloud metrics.jsonl every 60s and logs new steps to one SwanLab run.
"""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = "/root/autodl-tmp/zh-common-sense-corpus"


def load_env():
    for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def parse_cfg(toml_text: str) -> dict:
    import tomllib
    d = tomllib.loads(toml_text)
    flat = {}
    for section in ("model", "train"):
        for k, v in d.get(section, {}).items():
            flat[k] = v
    return flat


def pull(info):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=20, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file(REMOTE + "/checkpoints/v4_1b_cloud/metrics.jsonl") as f:
        raw = f.read().decode("utf-8", "ignore")
    with sftp.file(REMOTE + "/configs/cloud_4090d_24g.toml") as f:
        cfg = f.read().decode("utf-8", "ignore")
    c.close()
    recs = [json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
    return recs, cfg


def main():
    load_env()
    key = os.environ.get("SWANLAB_API_KEY")
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    recs, cfg = pull(info)
    import swanlab
    swanlab.login(api_key=key, relogin=True)
    swanlab.init(project="zh-common-sense", experiment_name="v4-1b-cloud-4090d",
                 config=parse_cfg(cfg))
    seen = 0          # number of records already handled
    last = 0
    print("mirror started", flush=True)
    while True:
        try:
            recs, cfg = pull(info)
            appended = recs[seen:]
            if appended and last > 100 and max(r["step"] for r in appended) < last:
                # training restarted: close the old run and start a new one
                swanlab.finish()
                swanlab.login(api_key=key, relogin=True)
                name = "v4-1b-cloud-4090d-" + time.strftime("%m%d-%H%M")
                swanlab.init(project="zh-common-sense", experiment_name=name,
                             config=parse_cfg(cfg))
                seen = 0
                last = 0
                appended = recs
                print("detected restart, new run " + name, flush=True)
            for r in appended:
                step = r["step"]
                if r.get("eval"):
                    swanlab.log({"val/loss": r.get("val_loss"), "val/ppl": r.get("val_ppl")}, step=step)
                else:
                    swanlab.log({k: r.get(k) for k in ("loss", "lr", "grad_norm", "param_norm",
                                                       "tok_per_s", "mfu", "gpu_alloc_gb",
                                                       "skipped") if k in r}, step=step)
            if appended:
                seen = len(recs)
                last = max(r["step"] for r in appended)
                print(f"mirrored {len(appended)} to step {last}", flush=True)
        except Exception as e:  # noqa: BLE001
            print("mirror error", type(e).__name__, str(e)[:120], flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()

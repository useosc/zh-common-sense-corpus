"""Replace the cloud SwanLab logger with prefixed metric keys and restart it."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LOGGER = '''import json, os, time
import swanlab

KEY = os.environ["SWANLAB_API_KEY"]
MET = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/metrics.jsonl"
RUN = "v4-1b-cloud-4090d"

swanlab.login(api_key=KEY, relogin=True)
swanlab.init(project="zh-common-sense", experiment_name=RUN,
             config={"batch_size": 8, "grad_accum": 1, "seq_len": 512, "lr": 1e-4,
                     "optimizer": "adamw", "compile": True, "grad_checkpoint": False,
                     "gpu": "4090D"})
seen = 0
last = 0
while True:
    try:
        recs = []
        if os.path.exists(MET):
            for line in open(MET, encoding="utf-8", errors="ignore"):
                line = line.strip()
                if line.startswith("{"):
                    recs.append(json.loads(line))
        appended = recs[seen:]
        if appended and last > 100 and max(r["step"] for r in appended) < last:
            swanlab.finish()
            swanlab.login(api_key=KEY, relogin=True)
            swanlab.init(project="zh-common-sense",
                         experiment_name=RUN + "-" + time.strftime("%m%d-%H%M"))
            seen = 0
            appended = recs
        for r in appended:
            if r.get("eval"):
                swanlab.log({"val/loss": r.get("val_loss"), "val/ppl": r.get("val_ppl")},
                            step=r["step"])
            else:
                payload = {}
                keys = (("loss", "train/loss"), ("lr", "train/lr"),
                        ("grad_norm", "train/grad_norm"), ("param_norm", "train/param_norm"),
                        ("tok_per_s", "train/tok_per_s"), ("step_ms", "train/step_ms"),
                        ("tokens_seen", "train/tokens_seen"), ("epoch", "train/epoch"),
                        ("mfu", "train/mfu"), ("gpu_alloc_gb", "sys/gpu_alloc_gb"),
                        ("gpu_reserved_gb", "sys/gpu_reserved_gb"), ("skipped", "train/skipped"))
                for k, key in keys:
                    if k in r:
                        payload[key] = r[k]
                swanlab.log(payload, step=r["step"])
        if appended:
            seen = len(recs)
            last = max(r["step"] for r in appended)
            print("logged", last, flush=True)
    except Exception as e:
        print("err", type(e).__name__, str(e)[:100], flush=True)
    time.sleep(45)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    key = [l.split("=", 1)[1].strip() for l in open(os.path.join(ROOT, ".env"), encoding="utf-8")
           if l.startswith("SWANLAB_API_KEY")][0]
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/swan_logger.py", "w") as f:
        f.write(LOGGER)
    try:
        c.exec_command("pkill -f swan_logger.py", timeout=10)
    except Exception:
        pass
    c.close()

    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    cmd = ("cd /root/autodl-tmp && setsid nohup env SWANLAB_API_KEY=" + key +
           " /root/miniconda3/envs/swan/bin/python -u swan_logger.py "
           "> /root/autodl-tmp/swan_logger.log 2>&1 < /dev/null &")
    c.exec_command(cmd, timeout=10)
    c.close()
    print("logger restarted")


if __name__ == "__main__":
    main()

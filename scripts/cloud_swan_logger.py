"""Run SwanLab logger on the cloud instance (py3.10 env, no torch needed)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LOGGER = r'''import json, os, time
import swanlab

KEY = os.environ["SWANLAB_API_KEY"]
MET = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/metrics.jsonl"
RUN = "v4-1b-cloud-4090d"

def login():
    swanlab.login(api_key=KEY, relogin=True)

login()
swanlab.init(project="zh-common-sense", experiment_name=RUN, config={"batch_size": 16,
             "grad_accum": 1, "seq_len": 512, "lr": 5e-5, "optimizer": "lion",
             "compile": True, "grad_checkpoint": False, "gpu": "4090D"})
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
            login()
            RUN2 = RUN + "-" + time.strftime("%m%d-%H%M")
            swanlab.init(project="zh-common-sense", experiment_name=RUN2)
            seen = 0
            appended = recs
        for r in appended:
            if r.get("eval"):
                swanlab.log({"val/loss": r.get("val_loss"), "val/ppl": r.get("val_ppl")}, step=r["step"])
            else:
                swanlab.log({k: r[k] for k in ("loss", "lr", "grad_norm", "tok_per_s", "mfu")
                             if k in r}, step=r["step"])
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
    cmds = [
        "/root/miniconda3/bin/conda create -y -q -n swan python=3.10 > /tmp/conda.log 2>&1",
        "/root/miniconda3/envs/swan/bin/pip install -q swanlab > /tmp/pip.log 2>&1",
        ("cd /root/autodl-tmp && nohup env SWANLAB_API_KEY=%s "
         "/root/miniconda3/envs/swan/bin/python -u swan_logger.py > swan_logger.log 2>&1 &" % key),
    ]
    for cmd in cmds:
        si, so, se = c.exec_command(cmd, timeout=900)
        so.channel.recv_exit_status()
        print("done:", cmd.split()[0])
    c.exec_command("sleep 45", timeout=60)[1].channel.recv_exit_status()
    si, so, se = c.exec_command("tail -5 /root/autodl-tmp/swan_logger.log", timeout=60)
    print(so.read().decode()[-800:])
    c.close()


if __name__ == "__main__":
    main()

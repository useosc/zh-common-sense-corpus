"""Bootstrap the AutoDL instance: push .env, downloader, start downloading bins."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DL = r'''import os, sys, threading, time
import requests

REPO = "hellorobot/zh-common-sense-corpus-v4-tokens"
BASE = f"https://hf-mirror.com/datasets/{REPO}/resolve/main"
OUT = "/root/autodl-tmp/zh-common-sense-corpus/data/processed/v4"
os.makedirs(OUT, exist_ok=True)
shards = [f"train_{i:02d}" for i in range(27)]
sizes = {s: (532881340 if s == "train_26" else 2 * 1024 ** 3) for s in shards}

lock = threading.Lock()
done = {}

def fetch(name):
    dst = os.path.join(OUT, name + ".part")
    have = os.path.getsize(dst) if os.path.exists(dst) else 0
    if have >= sizes[name]:
        done[name] = True
        return
    hdr = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(8):
        try:
            with requests.get(BASE + "/" + name, headers=hdr, stream=True,
                              timeout=(20, 120)) as r:
                r.raise_for_status()
                mode = "ab" if have else "wb"
                got = have
                with open(dst, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
            if got >= sizes[name]:
                os.replace(dst, os.path.join(OUT, name))
                done[name] = True
                print("done", name, flush=True)
                return
        except Exception as e:
            print("retry", name, type(e).__name__, flush=True)
            time.sleep(2 + attempt)
    print("FAILED", name, flush=True)

ths = [threading.Thread(target=fetch, args=(s,), daemon=True) for s in shards]
for t in ths:
    t.start()
    time.sleep(0.5)

# append in order as soon as each is ready
keep = 0
for s in shards:
    while not done.get(s):
        time.sleep(5)
    with open(os.path.join(OUT, "train.bin"), "ab") as out, open(os.path.join(OUT, s), "rb") as f:
        while True:
            b = f.read(256 * 1024 * 1024)
            if not b:
                break
            out.write(b)
    os.remove(os.path.join(OUT, s))
    print("appended", s, flush=True)
print("ALL_APPENDED", flush=True)
'''

VAL = r'''import os, time
import requests
BASE = "https://hf-mirror.com/datasets/hellorobot/zh-common-sense-corpus-v4-tokens/resolve/main"
OUT = "/root/autodl-tmp/zh-common-sense-corpus/data/processed/v4/val.bin"
have = os.path.getsize(OUT) if os.path.exists(OUT) else 0
for attempt in range(10):
    try:
        with requests.get(BASE + "/val.bin", stream=True, timeout=(20, 120)) as r:
            r.raise_for_status()
            with open(OUT, "ab" if have else "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if os.path.getsize(OUT) >= 563021802:
            print("VAL_OK", flush=True)
            break
    except Exception as e:
        print("retry", e, flush=True)
        time.sleep(3)
'''

CFG = r'''[model]
arch = "dense"
vocab_size = 32768
d_model = 1536
n_layers = 32
n_heads = 16
n_kv_heads = 4
ffn_hidden = 4096
max_seq_len = 512
tie_embeddings = true
rope_theta = 10000.0

[train]
data_dir = "data/processed/v4"
out_dir = "checkpoints/v4_1b_cloud"
batch_size = 16
grad_accum = 1
lr = 0.00005
min_lr = 0.000005
warmup_steps = 200
max_steps = 300000
weight_decay = 0.01
beta1 = 0.9
beta2 = 0.99
grad_clip = 0.5
eval_interval = 500
eval_batches = 16
log_interval = 20
save_interval = 1000
seed = 2030
run_name = "v4-1b-cloud"
optimizer = "lion"
compile = true
fused_rms = false
grad_checkpoint = true
weights_dtype = "bf16"
param_norm_interval = 100
skip_grad_norm = 500
peak_tflops = 165.0
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    repo = "/root/autodl-tmp/zh-common-sense-corpus"

    env = {}
    for line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            env[k] = v
    with sftp.file(repo + "/.env", "w") as f:
        for k, v in env.items():
            f.write(f"{k}={v}\n")

    with sftp.file("/root/autodl-tmp/dl_bins.py", "w") as f:
        f.write(DL)
    with sftp.file("/root/autodl-tmp/dl_val.py", "w") as f:
        f.write(VAL)
    with sftp.file(repo + "/configs/cloud_4090d_24g.toml", "w") as f:
        f.write(CFG)

    for cmd in (
        f"cd {repo} && git pull -q",
        "cd /root/autodl-tmp && nohup /root/miniconda3/bin/python dl_bins.py > dl_bins.log 2>&1 &",
        "cd /root/autodl-tmp && nohup /root/miniconda3/bin/python dl_val.py > dl_val.log 2>&1 &",
    ):
        si, so, se = c.exec_command(cmd, timeout=60)
        print(so.read().decode()[-500:], se.read().decode()[-500:])

    print("started download")
    for i in range(40):
        si, so, se = c.exec_command("tail -3 /root/autodl-tmp/dl_bins.log; du -sh /root/autodl-tmp/zh-common-sense-corpus/data/processed/v4 2>/dev/null", timeout=60)
        out = so.read().decode()
        print(f"[{i}] " + out.replace("\n", " | "))
        if "ALL_APPENDED" in out:
            break
        time.sleep(30)
    c.close()


if __name__ == "__main__":
    main()

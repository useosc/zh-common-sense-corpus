"""Append the remaining 21 shards to train_full.bin on the cloud (background)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = r'''import hashlib, json, os, shutil, threading, time
import requests

REPO = "hellorobot/zh-common-sense-corpus-v4-tokens"
BASE = f"https://hf-mirror.com/datasets/{REPO}/resolve/main"
OUT = "/root/autodl-tmp/zh-common-sense-corpus/data/processed/v4"
FULL = os.path.join(OUT, "train_full.bin")
shards = [f"train_{i:02d}" for i in range(6, 27)]
sizes = {s: (532881340 if s == "train_26" else 2 * 1024 ** 3) for s in shards}
done = {}

if not os.path.exists(FULL):
    shutil.copyfile(os.path.join(OUT, "train.bin"), FULL)
print("full start", os.path.getsize(FULL), flush=True)

def fetch(name):
    dst = os.path.join(OUT, name + ".part2")
    for attempt in range(12):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if have > sizes[name]:
            os.remove(dst); have = 0
        if have == sizes[name]:
            os.replace(dst, os.path.join(OUT, name))
            done[name] = True
            print("done", name, flush=True)
            return
        hdr = {"User-Agent": "Mozilla/5.0"}
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            with requests.get(BASE + "/" + name, headers=hdr, stream=True, timeout=(20, 120)) as r:
                if r.status_code == 200 and have:
                    os.remove(dst); have = 0
                r.raise_for_status()
                got = have
                with open(dst, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk); got += len(chunk)
            if got == sizes[name]:
                os.replace(dst, os.path.join(OUT, name))
                done[name] = True
                print("done", name, flush=True)
                return
            print("mismatch", name, got, flush=True)
            if got > sizes[name]:
                os.remove(dst)
        except Exception as e:
            print("retry", name, type(e).__name__, flush=True)
            time.sleep(2 + attempt)
    print("FAILED", name, flush=True)

ths = [threading.Thread(target=fetch, args=(s,), daemon=True) for s in shards]
for t in ths:
    t.start()

for s in shards:
    while not done.get(s):
        time.sleep(3)
    with open(FULL, "ab") as out, open(os.path.join(OUT, s), "rb") as f:
        while True:
            b = f.read(256 * 1024 * 1024)
            if not b:
                break
            out.write(b)
    os.remove(os.path.join(OUT, s))
    print("appended", s, os.path.getsize(FULL), flush=True)

meta = json.load(open(os.path.join(OUT, "meta.json"), encoding="utf-8"))
meta["tokens_train"] = os.path.getsize(FULL) // 2
meta["shards"] = 27
json.dump(meta, open(os.path.join(OUT, "meta_full.json"), "w"), ensure_ascii=False, indent=2)
print("REST_DONE", os.path.getsize(FULL), flush=True)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/dl_rest.py", "w") as f:
        f.write(SCRIPT)
    si, so, se = c.exec_command(
        "cd /root/autodl-tmp && nohup /root/miniconda3/bin/python -u dl_rest.py "
        "> dl_rest.log 2>&1 & sleep 2; echo started", timeout=30)
    print(so.read().decode()[-200:])
    c.close()


if __name__ == "__main__":
    main()

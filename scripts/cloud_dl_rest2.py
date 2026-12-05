"""Background, throttled download of remaining shards (4 workers)."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = r'''import os, queue, shutil, threading, time
import requests

BASE = "https://hf-mirror.com/datasets/hellorobot/zh-common-sense-corpus-v4-tokens/resolve/main"
OUT = "/root/autodl-tmp/zh-common-sense-corpus/data/processed/v4"
FULL = os.path.join(OUT, "train_full.bin")
shards = [f"train_{i:02d}" for i in range(6, 27)]
sizes = {s: (532881340 if s == "train_26" else 2 * 1024 ** 3) for s in shards}

if not os.path.exists(FULL):
    shutil.copyfile(os.path.join(OUT, "train.bin"), FULL)
print("full", os.path.getsize(FULL), flush=True)

q = queue.Queue()
for s in shards:
    q.put(s)
done = {}

def worker():
    while True:
        try:
            name = q.get_nowait()
        except queue.Empty:
            return
        dst = os.path.join(OUT, name + ".part4")
        for attempt in range(30):
            have = os.path.getsize(dst) if os.path.exists(dst) else 0
            if have == sizes[name]:
                os.replace(dst, os.path.join(OUT, name))
                done[name] = True
                print("done", name, flush=True)
                break
            hdr = {"User-Agent": "Mozilla/5.0"}
            if have:
                hdr["Range"] = f"bytes={have}-"
            try:
                with requests.get(BASE + "/" + name, headers=hdr, stream=True,
                                  timeout=(30, 60)) as r:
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
                    break
            except Exception as e:
                print("retry", name, type(e).__name__, flush=True)
            time.sleep(3)

ths = [threading.Thread(target=worker, daemon=True) for _ in range(4)]
for t in ths:
    t.start()
for t in ths:
    t.join()

for s in shards:
    if not done.get(s):
        print("MISSING", s, flush=True)
        raise SystemExit(1)
    with open(FULL, "ab") as out, open(os.path.join(OUT, s), "rb") as f:
        while True:
            b = f.read(256 * 1024 * 1024)
            if not b:
                break
            out.write(b)
    os.remove(os.path.join(OUT, s))
    print("appended", s, os.path.getsize(FULL), flush=True)
print("REST_DONE", os.path.getsize(FULL), flush=True)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/dl_rest2.py", "w") as f:
        f.write(SCRIPT)
    si, so, se = c.exec_command(
        "pkill -f dl_rest.py; sleep 1; cd /root/autodl-tmp && nohup "
        "/root/miniconda3/bin/python -u dl_rest2.py > dl_rest2.log 2>&1 & sleep 2; echo ok",
        timeout=30)
    print(so.read().decode()[-100:])
    c.close()


if __name__ == "__main__":
    main()

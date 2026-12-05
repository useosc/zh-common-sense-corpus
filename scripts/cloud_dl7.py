"""Push a fixed 6-shard downloader (Range-aware) to the cloud and start it."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = r'''import hashlib, json, os, threading, time
import requests

REPO = "hellorobot/zh-common-sense-corpus-v4-tokens"
BASE = f"https://hf-mirror.com/datasets/{REPO}/resolve/main"
REPO_DIR = "/root/autodl-tmp/zh-common-sense-corpus"
OUT = REPO_DIR + "/data/processed/v4"
os.makedirs(OUT, exist_ok=True)
shards = [f"train_{i:02d}" for i in range(6)]
SIZE = 2 * 1024 ** 3
done = {}

def fetch(name):
    dst = os.path.join(OUT, name + ".part")
    for attempt in range(10):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if have > SIZE:
            os.remove(dst)
            have = 0
        if have == SIZE:
            os.replace(dst, os.path.join(OUT, name))
            done[name] = True
            print("done", name, flush=True)
            return
        hdr = {"User-Agent": "Mozilla/5.0"}
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            with requests.get(BASE + "/" + name, headers=hdr, stream=True,
                              timeout=(20, 120)) as r:
                if r.status_code == 200 and have:
                    os.remove(dst)
                    have = 0
                r.raise_for_status()
                got = have
                with open(dst, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
            if got == SIZE:
                os.replace(dst, os.path.join(OUT, name))
                done[name] = True
                print("done", name, flush=True)
                return
            print("size mismatch", name, got, flush=True)
            if got > SIZE:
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
    with open(os.path.join(OUT, "train.bin"), "ab") as out, open(os.path.join(OUT, s), "rb") as f:
        while True:
            b = f.read(256 * 1024 * 1024)
            if not b:
                break
            out.write(b)
    os.remove(os.path.join(OUT, s))
    print("appended", s, flush=True)

val = os.path.join(OUT, "val.bin")
if not os.path.exists(val) or os.path.getsize(val) != 563021802:
    with requests.get(BASE + "/val.bin", headers={"User-Agent": "Mozilla/5.0"},
                      stream=True, timeout=(20, 120)) as r:
        r.raise_for_status()
        with open(val, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)

tok = REPO_DIR + "/tokenizer/artifacts/tokenizer.json"
sha = hashlib.sha256(open(tok, "rb").read()).hexdigest()
tb = os.path.getsize(os.path.join(OUT, "train.bin"))
vb = os.path.getsize(val)
meta = {"tokenizer": "tokenizer/artifacts/tokenizer.json", "tokenizer_sha256": sha,
        "vocab_size": 32768, "dtype": "uint16", "tokens_train": tb // 2,
        "tokens_val": vb // 2, "shards": 6}
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), ensure_ascii=False, indent=2)
print("ALL_DONE", tb, vb, flush=True)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/dl7.py", "w") as f:
        f.write(SCRIPT)
    c.exec_command("pkill -f dl6.py; sleep 1; rm -rf "
                   "/root/autodl-tmp/zh-common-sense-corpus/data/processed/v4/*", timeout=30)
    c.exec_command("cd /root/autodl-tmp && nohup /root/miniconda3/bin/python -u dl7.py "
                   "> dl7.log 2>&1 &", timeout=30)
    print("started dl7")
    c.close()


if __name__ == "__main__":
    main()

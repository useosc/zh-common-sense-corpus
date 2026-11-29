"""Download v3 sources on the cloud box, using a pre-built manifest.

  python scripts/download_sources.py --workers 8
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time

import requests

OUT = "data/sources"
LOG = "logs/download_v3.log"
MANIFEST = "data/sources/manifest_v3.json"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path, "skip", os.path.getsize(path)
    t0 = time.time()
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(20, 120), headers=HEADERS) as r:
                r.raise_for_status()
                total = 0
                with open(path + ".part", "wb") as f:
                    for chunk in r.iter_content(16 * 1024 * 1024):
                        f.write(chunk)
                        total += len(chunk)
                os.replace(path + ".part", path)
                return path, f"{total/1e6:.0f}MB {total/(time.time()-t0)/1e6:.1f}MB/s", total
        except Exception as e:
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
            say(f"retry {os.path.basename(path)}: {type(e).__name__} {str(e)[:80]}")
            time.sleep(3)
    return path, "FAILED", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(LOG.rsplit("/", 1)[0], exist_ok=True)
    man = json.load(open(MANIFEST, encoding="utf-8"))
    tasks = []
    for source, urls in man.items():
        for u in urls:
            name = u.split("/")[-1]
            tasks.append((u, os.path.join(OUT, source, name)))
    for _, path in tasks:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    say(f"downloading {len(tasks)} files with {args.workers} workers")
    total = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for path, status, size in ex.map(lambda t: fetch(*t), tasks):
            total += size
            say(f"{path} {status} total={total/1e9:.1f}GB")
    json.dump({"bytes": total}, open(os.path.join(OUT, "download_meta.json"), "w"), indent=2)
    say("DOWNLOAD_DONE")


if __name__ == "__main__":
    main()

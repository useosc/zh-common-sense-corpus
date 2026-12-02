"""Download a range of manifest entries in parallel (wave-based)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time

import requests

MANIFEST = "data/sources/full_manifest.json"
OUT = "data/sources/wave"
LOG = "logs/full_download.log"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(entry):
    path = os.path.join(OUT, entry["name"])
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path, "skip", os.path.getsize(path)
    t0 = time.time()
    for attempt in range(3):
        try:
            with requests.get(entry["url"], stream=True, timeout=(20, 120), headers=HEADERS) as r:
                r.raise_for_status()
                total = 0
                with open(path + ".part", "wb") as f:
                    for chunk in r.iter_content(16 * 1024 * 1024):
                        f.write(chunk)
                        total += len(chunk)
                os.replace(path + ".part", path)
                return path, f"{total/1e6:.0f}MB {total/(time.time()-t0)/1e6:.1f}MB/s", total
        except Exception as e:  # noqa: BLE001
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
            say(f"retry {entry['name']} {type(e).__name__}")
            time.sleep(3)
    return path, "FAILED", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    entries = json.load(open(MANIFEST, encoding="utf-8"))[args.start:args.end]
    say(f"wave entries {args.start}:{args.end} = {len(entries)}")
    total = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for path, status, size in ex.map(fetch, entries):
            total += size
            say(f"{os.path.basename(path)} {status} total={total/1e9:.1f}GB")
    say(f"WAVE_DOWNLOAD_DONE {args.start}:{args.end} {total/1e9:.1f}GB")


if __name__ == "__main__":
    main()

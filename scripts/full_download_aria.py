"""Download manifest range with aria2c (multi-connection, resume)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import time

MANIFEST = "data/sources/full_manifest.json"
OUT = "data/sources/wave"
LOG = "logs/full_download.log"


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(entry):
    path = os.path.join(OUT, entry["name"])
    base = entry["name"].replace(".jsonl", "").replace(".parquet", "")
    part = os.path.join("data/processed/full", f"part__{base}.parquet")
    if os.path.exists(part) and os.path.getsize(part) > 100_000:
        return path, "already-filtered", 0
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path, "skip", os.path.getsize(path)
    for attempt in range(3):
        cmd = ["aria2c", "-x", "8", "-s", "8", "-k", "1M", "--file-allocation=none",
               "-c", "--auto-file-renaming=false", "--allow-overwrite=true",
               "-d", OUT, "-o", entry["name"], entry["url"]]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=1800)
            if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
                return path, f"{os.path.getsize(path)/1e6:.0f}MB", os.path.getsize(path)
            say(f"retry {entry['name']} rc={r.returncode}")
        except subprocess.TimeoutExpired:
            say(f"timeout {entry['name']}")
        time.sleep(5)
    return path, "FAILED", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    entries = json.load(open(MANIFEST, encoding="utf-8"))[args.start:args.end]
    say(f"aria2 wave {args.start}:{args.end} = {len(entries)}")
    total = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for path, status, size in ex.map(fetch, entries):
            total += size
            say(f"{os.path.basename(path)} {status} total={total/1e9:.1f}GB")
    say(f"WAVE_DOWNLOAD_DONE {args.start}:{args.end} {total/1e9:.1f}GB")


if __name__ == "__main__":
    main()

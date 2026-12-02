"""Download manifest range with huggingface_hub (resume, retries, mirror)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import time

from huggingface_hub import hf_hub_download

MANIFEST = "data/sources/full_manifest.json"
OUT = "data/sources/wave"
LOG = "logs/full_download.log"


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse(url):
    m = re.search(r"datasets/([^/]+/[^/]+)/resolve/main/(.+)", url)
    return (m.group(1), m.group(2)) if m else (None, None)


def fetch(entry):
    name = entry["name"]
    path = os.path.join(OUT, name)
    base = name.replace(".jsonl", "").replace(".parquet", "")
    part = os.path.join("data/processed/full", f"part__{base}.parquet")
    if os.path.exists(part) and os.path.getsize(part) > 100_000:
        return name, "already-filtered", 0
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return name, "skip", os.path.getsize(path)
    repo, filename = parse(entry["url"])
    for attempt in range(3):
        try:
            p = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset",
                                local_dir=OUT)
            size = os.path.getsize(p)
            if p != path:
                os.replace(p, path)
            return name, f"{size/1e6:.0f}MB", size
        except Exception as e:  # noqa: BLE001
            say(f"retry {name} {type(e).__name__}")
            time.sleep(5 * (attempt + 1))
    return name, "FAILED", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    entries = json.load(open(MANIFEST, encoding="utf-8"))[args.start:args.end]
    say(f"hf wave {args.start}:{args.end} n={len(entries)}")
    total = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for name, status, size in ex.map(fetch, entries):
            total += size
            say(f"{name} {status} total={total/1e9:.1f}GB")
    say(f"WAVE_DOWNLOAD_DONE {args.start}:{args.end} {total/1e9:.1f}GB")


if __name__ == "__main__":
    main()

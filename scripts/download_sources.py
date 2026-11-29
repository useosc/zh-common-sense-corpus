"""Download v3 sources on the cloud box: SkyPile, FineWeb-2 (zh), Wikipedia (zh).

  python scripts/download_sources.py --skypile 110 --fineweb 4 --wiki 6
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time

import requests

BASE_HF = "https://huggingface.co"
OUT = "data/sources"
LOG = "logs/download_v3.log"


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
            with requests.get(url, stream=True, timeout=(20, 120)) as r:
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
    ap.add_argument("--skypile", type=int, default=110)
    ap.add_argument("--fineweb", type=int, default=4)
    ap.add_argument("--wiki", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(LOG.rsplit("/", 1)[0], exist_ok=True)

    from huggingface_hub import HfApi
    api = HfApi()

    sky_all = [f for f in api.list_repo_files("Skywork/SkyPile-150B", repo_type="dataset") if f.endswith(".jsonl")]
    # spread across dumps for diversity
    step = max(1, len(sky_all) // args.skypile)
    sky = sky_all[::step][: args.skypile]
    fw_all = sorted(f for f in api.list_repo_files("HuggingFaceFW/fineweb-2", repo_type="dataset")
                    if f.startswith("data/cmn_Hani/train/"))
    fw = fw_all[: args.fineweb]
    wiki_all = sorted(f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
                      if f.startswith("20231101.zh/"))
    wiki = wiki_all[: args.wiki]

    tasks = []
    for f in sky:
        tasks.append((f"{BASE_HF}/datasets/Skywork/SkyPile-150B/resolve/main/{f}",
                      os.path.join(OUT, "skypile", os.path.basename(f))))
    for f in fw:
        tasks.append((f"{BASE_HF}/datasets/HuggingFaceFW/fineweb-2/resolve/main/{f}",
                      os.path.join(OUT, "fineweb2", os.path.basename(f))))
    for f in wiki:
        tasks.append((f"{BASE_HF}/datasets/wikimedia/wikipedia/resolve/main/{f}",
                      os.path.join(OUT, "wikipedia", os.path.basename(f))))
    for _, path in tasks:
        os.makedirs(os.path.dirname(path), exist_ok=True)

    say(f"downloading {len(tasks)} files with {args.workers} workers")
    total_bytes = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for path, status, size in ex.map(lambda t: fetch(*t), tasks):
            total_bytes += size
            say(f"{path} {status} total={total_bytes/1e9:.1f}GB")
    manifest = {"files": [p for _, p in tasks], "bytes": total_bytes}
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    say("DOWNLOAD_DONE")


if __name__ == "__main__":
    main()

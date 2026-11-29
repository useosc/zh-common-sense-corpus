"""Download SkyPile shards from an explicit file list (the dataset has 437 files
across 20 crawl dumps, so sequential indices are wrong).

  python scripts/download_list.py --target 64
"""
from __future__ import annotations

import argparse
import os
import time

import requests

LIST = "data/sources/filelist.txt"
OUT = "data/sources/skypile"
BASE = "https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/"


def already(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 500 * 1024 * 1024


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = [l.strip() for l in open(LIST, encoding="utf-8") if l.strip()]
    have = [f for f in files if already(os.path.join(OUT, os.path.basename(f)))]
    print(f"have {len(have)} / target {args.target}", flush=True)
    if len(have) >= args.target:
        print("DOWNLOAD_DONE")
        return

    for rel in files:
        if len(have) >= args.target:
            break
        name = os.path.basename(rel)
        path = os.path.join(OUT, name)
        if already(path):
            continue
        for attempt in range(3):
            t0 = time.time()
            try:
                with requests.get(BASE + rel, stream=True, timeout=(20, 120)) as r:
                    r.raise_for_status()
                    total = int(r.headers.get("content-length", 0))
                    got = 0
                    with open(path, "wb") as f:
                        for chunk in r.iter_content(8 * 1024 * 1024):
                            f.write(chunk)
                            got += len(chunk)
                            if time.time() - t0 > 600:
                                raise TimeoutError("too slow")
                size = os.path.getsize(path)
                dt = time.time() - t0
                if size > 500 * 1024 * 1024:
                    have.append(rel)
                    print(f"ok {name} {size/1e9:.2f}GB {size/dt/1e6:.1f}MB/s ({len(have)}/{args.target})", flush=True)
                    break
                raise IOError(f"short file {size}")
            except Exception as e:
                print(f"retry {name}: {type(e).__name__}: {str(e)[:100]}", flush=True)
                if os.path.exists(path):
                    os.remove(path)
                time.sleep(3)
    print("DOWNLOAD_DONE" if len(have) >= args.target else f"PARTIAL {len(have)}/{args.target}")


if __name__ == "__main__":
    main()

"""Parallel SkyPile downloader with explicit file list.

Existing files named zh_XXXX.jsonl are renamed to the canonical list basename
(2020-40_zh_head_XXXX.jsonl) so they are not downloaded twice.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import time

import requests

LIST = "data/sources/filelist.txt"
OUT = "data/sources/skypile"
BASE = "https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/"
TARGET = int(os.environ.get("TARGET", 64))
WORKERS = int(os.environ.get("DL_WORKERS", 4))


def canonical_name(rel: str) -> str:
    return os.path.basename(rel)


def migrate():
    files = [l.strip() for l in open(LIST, encoding="utf-8") if l.strip()]
    for i, rel in enumerate(files[:80]):
        old = os.path.join(OUT, f"zh_{i:04d}.jsonl")
        new = os.path.join(OUT, canonical_name(rel))
        if os.path.exists(old) and not os.path.exists(new):
            os.replace(old, new)
        elif os.path.exists(old) and os.path.exists(new):
            if os.path.getsize(old) > os.path.getsize(new):
                os.replace(old, new)
            else:
                os.remove(old)


def valid(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 500 * 1024 * 1024


def download(rel: str) -> tuple[str, str]:
    path = os.path.join(OUT, canonical_name(rel))
    if valid(path):
        return rel, "skip"
    for attempt in range(3):
        t0 = time.time()
        try:
            with requests.get(BASE + rel, stream=True, timeout=(20, 90)) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_content(8 * 1024 * 1024):
                        f.write(chunk)
                        if time.time() - t0 > 900:
                            raise TimeoutError("slow")
            size = os.path.getsize(path)
            if size > 500 * 1024 * 1024:
                return rel, f"ok {size/1e9:.2f}GB {size/(time.time()-t0)/1e6:.0f}MB/s"
            raise IOError("short")
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            time.sleep(2)
            last = f"{type(e).__name__}: {str(e)[:60]}"
    return rel, f"FAILED {last}"


def main():
    os.makedirs(OUT, exist_ok=True)
    migrate()
    files = [l.strip() for l in open(LIST, encoding="utf-8") if l.strip()]
    have = [f for f in files if valid(os.path.join(OUT, canonical_name(f)))]
    print(f"have {len(have)} / target {TARGET}", flush=True)
    todo = [f for f in files if not valid(os.path.join(OUT, canonical_name(f)))]
    todo = todo[: max(0, TARGET - len(have))]
    print(f"downloading {len(todo)} files with {WORKERS} workers", flush=True)

    done = len(have)
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for rel, status in ex.map(download, todo):
            if status.startswith("ok"):
                done += 1
            print(f"{canonical_name(rel)}: {status} ({done}/{TARGET})", flush=True)
    print("DOWNLOAD_DONE" if done >= TARGET else f"PARTIAL {done}/{TARGET}")


if __name__ == "__main__":
    main()

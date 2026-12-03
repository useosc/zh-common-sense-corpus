"""Resumable multi-threaded downloader for HF bins via hf-mirror (no VPN needed)."""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = ("https://hf-mirror.com/datasets/hellorobot/zh-common-sense-corpus-v4-tokens"
        "/resolve/main/")
OUT = "data/processed/v4"
FILES = [f"train_{i:02d}" for i in range(27)] + ["val.bin", "meta.json", "tokenizer_v4.json"]
N_THREADS = 16
HDR = {"User-Agent": "Mozilla/5.0"}


def size_of(name):
    r = requests.head(BASE + name, timeout=30, headers=HDR, allow_redirects=True)
    r.raise_for_status()
    return int(r.headers.get("Content-Length", 0))


def download(name, total):
    dst = os.path.join(OUT, name)
    if os.path.exists(dst) and os.path.getsize(dst) == total and total > 0:
        return name, total, "exists"
    part = dst + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have >= total and total > 0:
        os.replace(part, dst)
        return name, total, "resumed"
    headers = dict(HDR)
    if have:
        headers["Range"] = f"bytes={have}-"
    for attempt in range(5):
        try:
            with requests.get(BASE + name, stream=True, timeout=(20, 120), headers=headers) as r:
                if r.status_code == 416:
                    os.replace(part, dst)
                    return name, total, "done"
                r.raise_for_status()
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
            if total == 0 or have >= total:
                os.replace(part, dst)
                return name, total, "done"
        except Exception as e:  # noqa: BLE001
            print(f"retry {name} {type(e).__name__} {have}/{total}", flush=True)
            time.sleep(5 * (attempt + 1))
            headers = dict(HDR)
            if have:
                headers["Range"] = f"bytes={have}-"
    return name, have, "FAILED"


def main():
    os.makedirs(OUT, exist_ok=True)
    todo = [f for f in FILES if f not in ("meta.json", "tokenizer_v4.json")]
    sizes = {}
    with ThreadPoolExecutor(8) as ex:
        for name, total in zip(todo, ex.map(size_of, todo)):
            sizes[name] = total
    grand = sum(sizes.values())
    print(f"files={len(todo)} total={grand/1e9:.1f}GB", flush=True)
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(N_THREADS) as ex:
        futs = [ex.submit(download, n, sizes[n]) for n in todo]
        for f in as_completed(futs):
            name, got, status = f.result()
            done += got
            dt = time.time() - t0
            print(f"{name} {status} {got/1e6:.0f}MB progress={done/1e9:.1f}/{grand/1e9:.1f}GB "
                  f"{done/1e6/dt:.1f}MB/s", flush=True)
    print("DOWNLOAD_DONE", flush=True)


if __name__ == "__main__":
    main()

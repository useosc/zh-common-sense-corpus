"""Robust resumable downloader for v4 bins (fixed sizes, 8 threads, retry loop)."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = ("https://hf-mirror.com/datasets/hellorobot/zh-common-sense-corpus-v4-tokens"
        "/resolve/main/")
OUT = "data/processed/v4"
HDR = {"User-Agent": "Mozilla/5.0"}
GIB = 2 * 1024 ** 3
SIZES = {f"train_{i:02d}": GIB for i in range(26)}
SIZES["train_26"] = 532881340
SIZES["val.bin"] = 563021802


def fetch(name):
    total = SIZES[name]
    dst = os.path.join(OUT, name)
    if os.path.exists(dst) and os.path.getsize(dst) == total:
        return name, "exists"
    part = dst + ".part"
    for attempt in range(20):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= total:
            os.replace(part, dst)
            return name, "done"
        headers = dict(HDR)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(BASE + name, stream=True, timeout=(30, 120), headers=headers) as r:
                r.raise_for_status()
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
            if have >= total:
                os.replace(part, dst)
                return name, "done"
        except Exception:  # noqa: BLE001
            time.sleep(min(60, 3 * (attempt + 1)))
    return name, "FAILED"


def main():
    os.makedirs(OUT, exist_ok=True)
    print("start", flush=True)
    for rnd in range(30):
        todo = [n for n in SIZES if not (os.path.exists(os.path.join(OUT, n))
                                         and os.path.getsize(os.path.join(OUT, n)) == SIZES[n])]
        if not todo:
            print("ALL_DONE", flush=True)
            return
        print(f"round {rnd}: {len(todo)} files", flush=True)
        with ThreadPoolExecutor(8) as ex:
            futs = [ex.submit(fetch, n) for n in todo]
            for f in as_completed(futs):
                name, status = f.result()
                print(name, status, flush=True)
        time.sleep(10)
    print("GAVE_UP", flush=True)


if __name__ == "__main__":
    main()

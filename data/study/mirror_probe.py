"""Probe several HF mirrors for the v4 bins."""
from __future__ import annotations

import time

import requests

REPO = "hellorobot/zh-common-sense-corpus-v4-tokens"
NAME = "train_00"
CANDIDATES = [
    ("hf-mirror", f"https://hf-mirror.com/datasets/{REPO}/resolve/main/{NAME}"),
    ("aifasthub", f"https://aifasthub.com/datasets/{REPO}/resolve/main/{NAME}"),
    ("huggingface", f"https://huggingface.co/datasets/{REPO}/resolve/main/{NAME}"),
    ("wisemodel", f"https://wisemodel.cn/datasets/{REPO}/resolve/main/{NAME}"),
    ("openi", f"https://openi.pcl.ac.cn/api/v1/datasets/{REPO}/files/{NAME}"),
]
HDR = {"User-Agent": "Mozilla/5.0"}

for name, url in CANDIDATES:
    t0 = time.time()
    try:
        r = requests.get(url, stream=True, timeout=(10, 30), headers=HDR)
        if r.status_code != 200:
            print(f"{name}: HTTP {r.status_code}")
            continue
        got = 0
        for chunk in r.iter_content(1 << 20):
            got += len(chunk)
            if got >= 8 * 1024 * 1024:
                break
        dt = time.time() - t0
        print(f"{name}: {got/1e6:.1f}MB {got/dt/1e6:.1f}MB/s")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: {type(e).__name__} {str(e)[:80]}")

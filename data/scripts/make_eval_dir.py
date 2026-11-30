"""Build a single val.bin + meta.json for evaluating a v3 checkpoint.

The per-bucket bins store train/val separately; eval helpers expect one val.bin
and a meta.json with bytes_per_token, so concatenate the val bins.
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = "data/tokenized_v3"
OUT = "data/tokenized_v3_eval"
BUCKETS = ["T0", "T1", "T2", "T3", "U", "F2", "F1"]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(f"{ROOT}/meta.json", encoding="utf-8"))
    parts = []
    total = 0
    for b in BUCKETS:
        path = f"{ROOT}/{b}_val.bin"
        if not os.path.exists(path):
            continue
        arr = np.fromfile(path, dtype=np.uint16)
        parts.append(arr)
        total += len(arr)
    val = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)
    val.tofile(f"{OUT}/val.bin")
    # a tiny train.bin placeholder is not needed; evaluator only reads val
    out_meta = {"tokens_val": int(total), "bytes_per_token": meta["bytes_per_token"],
                "vocab_size": meta["vocab_size"], "eos_id": meta["eos_id"]}
    json.dump(out_meta, open(f"{OUT}/meta.json", "w"), indent=2)
    print(json.dumps(out_meta, indent=2))


if __name__ == "__main__":
    main()

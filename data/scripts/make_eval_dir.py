"""Build a single val.bin + meta.json for evaluating a v3 checkpoint.

Eval helpers expect train.bin/val.bin + meta.json in one dir; we only need val,
so train.bin is a copy of the first few MB of val (never sampled for eval).
"""
from __future__ import annotations

import json
import os
import shutil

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
    # placeholder train.bin: the evaluator only reads val, but constructs a dataset
    np.zeros(1024, dtype=np.uint16).tofile(f"{OUT}/train.bin")
    out_meta = {"tokens_val": int(total), "tokens_train": 1024,
                "bytes_per_token": meta["bytes_per_token"],
                "vocab_size": meta["vocab_size"], "eos_id": meta["eos_id"]}
    json.dump(out_meta, open(f"{OUT}/meta.json", "w"), indent=2)
    print(json.dumps(out_meta, indent=2))


if __name__ == "__main__":
    main()

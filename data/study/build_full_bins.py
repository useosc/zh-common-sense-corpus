"""Concatenate all 27 shards into the full train.bin and write official meta."""
from __future__ import annotations

import hashlib
import json
import os
import shutil

OUT = "data/processed/v4"
shards = [os.path.join(OUT, f"train_{i:02d}") for i in range(27)]
missing = [p for p in shards if not os.path.exists(p)]
if missing:
    raise SystemExit(f"missing shards: {missing}")

tmp = os.path.join(OUT, "train.bin.tmp")
with open(tmp, "wb") as out:
    for p in shards:
        with open(p, "rb") as f:
            shutil.copyfileobj(f, out, 256 * 1024 * 1024)
os.replace(tmp, os.path.join(OUT, "train.bin"))

train_bytes = os.path.getsize(os.path.join(OUT, "train.bin"))
val_bytes = os.path.getsize(os.path.join(OUT, "val.bin"))
sha = hashlib.sha256(open("tokenizer/artifacts/tokenizer.json", "rb").read()).hexdigest()
meta = {"tokenizer": "tokenizer/artifacts/tokenizer.json", "tokenizer_sha256": sha,
        "vocab_size": 32768, "dtype": "uint16",
        "tokens_train": train_bytes // 2, "tokens_val": val_bytes // 2,
        "shards": 27}
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), ensure_ascii=False, indent=2)
print(json.dumps(meta, indent=2))
print("train.bin", train_bytes / 1e9, "GB", "val", val_bytes / 1e9, "GB")

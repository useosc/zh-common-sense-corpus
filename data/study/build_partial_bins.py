"""Build train.bin/val.bin from whatever shards are complete (partial prototype)."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil

OUT = "data/processed/v4"
GIB = 2 * 1024 ** 3
expected = {f"train_{i:02d}": GIB for i in range(26)}
expected["train_26"] = 532881340

parts = []
for name, size in sorted(expected.items()):
    p = os.path.join(OUT, name)
    if os.path.exists(p) and os.path.getsize(p) == size:
        parts.append(p)
print("complete shards", len(parts), [os.path.basename(p) for p in parts])

train_path = os.path.join(OUT, "train.bin")
with open(train_path, "wb") as out:
    for p in parts:
        with open(p, "rb") as f:
            shutil.copyfileobj(f, out, 128 * 1024 * 1024)

total = os.path.getsize(train_path)
val_bytes = 20 * 1024 * 1024  # 10M tokens
with open(train_path, "rb") as f:
    f.seek(total - val_bytes)
    val = f.read()
with open(os.path.join(OUT, "val.bin"), "wb") as f:
    f.write(val)

sha = hashlib.sha256(open("tokenizer/artifacts/tokenizer.json", "rb").read()).hexdigest()
meta = {"tokenizer": "tokenizer/artifacts/tokenizer.json", "tokenizer_sha256": sha,
        "vocab_size": 32768, "dtype": "uint16",
        "tokens_train": (total - val_bytes) // 2, "tokens_val": val_bytes // 2,
        "note": "partial: built from complete shards only"}
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), ensure_ascii=False, indent=2)
print(json.dumps(meta, indent=2))
print("train.bin", total / 1e9, "GB")

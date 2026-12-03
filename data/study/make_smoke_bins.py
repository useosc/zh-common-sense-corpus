import hashlib
import json
import os

import numpy as np

os.makedirs("data/processed/v4_smoke", exist_ok=True)
rng = np.random.default_rng(0)
rng.integers(0, 32768, size=2_000_000, dtype=np.uint16).tofile("data/processed/v4_smoke/train.bin")
rng.integers(0, 32768, size=100_000, dtype=np.uint16).tofile("data/processed/v4_smoke/val.bin")
sha = hashlib.sha256(open("tokenizer/artifacts/tokenizer.json", "rb").read()).hexdigest()
json.dump({"tokenizer_sha256": sha, "vocab_size": 32768, "dtype": "uint16",
           "tokens_train": 2_000_000, "tokens_val": 100_000},
          open("data/processed/v4_smoke/meta.json", "w"))
print("smoke bins ready", sha[:12])

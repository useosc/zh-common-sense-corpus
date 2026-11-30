#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
/root/miniconda3/envs/cs/bin/python - <<'PY'
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
for b in ["F1", "F2", "T0", "U"]:
    try:
        data = np.memmap(f"data/tokenized_v3/{b}_val.bin", dtype=np.uint16, mode="r")
        s = tok.decode(data[:80].tolist(), skip_special_tokens=False)
        print(b, "->", repr(s[:160]))
    except Exception as e:
        print(b, "ERR", e)
PY

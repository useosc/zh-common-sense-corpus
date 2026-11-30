#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f "train/train.py --config configs/v3_mid.toml" 2>/dev/null || true
sleep 2
cp tokenizer/artifacts/tokenizer.json /root/autodl-tmp/tokenizer_1203.json
/root/miniconda3/envs/cs/bin/python tokenizer/train_tok.py --dir data/processed/unique --mb 120 2>&1 | tail -3
/root/miniconda3/envs/cs/bin/python - <<'PY'
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
for b in ["F1", "F2"]:
    data = np.memmap(f"data/tokenized_v3/{b}_val.bin", dtype=np.uint16, mode="r")
    print(b, "->", repr(tok.decode(data[:60].tolist(), skip_special_tokens=False)[:120]))
PY

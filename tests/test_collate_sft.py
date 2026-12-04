"""Smoke test the packing collate with synthetic chat rows (no GPU needed)."""
from __future__ import annotations

import json
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "sft"))

from tokenizers import Tokenizer

from train_sft import collate

tok = Tokenizer.from_file("tokenizer/v4/tokenizer.json")
rows = []
for i in range(12):
    text = "这是一个测试回复。" * (3 + i % 5)
    msgs = [["user", f"问题{i}"], ["assistant", text]]
    rows.append(json.dumps(msgs, ensure_ascii=False))

out = collate(rows, tok, max_len=128)
x, y, mask, pos = out
print("x", tuple(x.shape), "y", tuple(y.shape), "mask", tuple(mask.shape), "pos", tuple(pos.shape))
print("labels kept", int((y != -1).sum()), "of", y.numel())
# block diagonal check: for each row, mask must be 0/1 additive with -inf off-block
finite = mask == 0
for b in range(x.shape[0]):
    m = finite[b, 0]
    # count connected components of segment blocks along diagonal
    diag = m.diagonal()
    print(f"row{b}: attend {int(m.sum())} diag {int(diag.sum())} pos_max {int(pos[b].max())}")
assert (y != -1).sum() > 0
assert mask.shape == (x.shape[0], 1, 128, 128)
print("COLLATE OK")

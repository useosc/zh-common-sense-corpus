"""Sample SFT rows for manual quality review -> docs/10-sft-samples.md."""
from __future__ import annotations

import glob
import json
import random

import pyarrow.parquet as pq

random.seed(7)
rows = []
for path in sorted(glob.glob("data/sft/train-*.parquet")):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000, columns=["messages", "source", "n_turns"]):
        for m, s, n in zip(batch.column("messages").to_pylist(),
                           batch.column("source").to_pylist(),
                           batch.column("n_turns").to_pylist()):
            rows.append((m, s, n))
    if len(rows) >= 20000:
        break

sample = random.sample(rows, min(20, len(rows)))
lines = ["# 10 — SFT 数据抽查（随机 20 条）", ""]
for i, (m, s, n) in enumerate(sample, 1):
    msgs = json.loads(m)
    lines.append(f"## {i}. source={s} turns={n}")
    for role, text in msgs:
        text = text.replace("\n", " ")
        lines.append(f"- **{role}**: {text[:300]}")
    lines.append("")
open("docs/10-sft-samples.md", "w", encoding="utf-8").write("\n".join(lines))
print("wrote docs/10-sft-samples.md", len(sample))

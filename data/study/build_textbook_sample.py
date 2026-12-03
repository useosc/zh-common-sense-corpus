"""Build 2k sample from K12 + MiniCorpus textbooks for quality labeling."""
import glob
import json
import random

import pyarrow.parquet as pq

random.seed(5)
rows = []

# K12: jsonl with content field
with open("data/textbooks/k12/textbook.jsonl", encoding="utf-8") as f:
    k12 = [json.loads(line) for line in f]
print("k12 docs", len(k12), "sample keys", list(k12[0].keys()))
for d in k12:
    t = (d.get("content") or "").strip()
    if len(t) >= 200:
        rows.append({"text": t[:600], "source": "k12_textbook", "subset": d.get("subset", "")})

# MiniCorpus: parquet, take 1500 random
files = sorted(glob.glob("data/textbooks/minicorpus/textbook-zh/*.parquet"))
pool = []
for p in files:
    pf = pq.ParquetFile(p)
    for b in pf.iter_batches(batch_size=2048, columns=["text"]):
        for t in b.column("text").to_pylist():
            t = (t or "").strip()
            if len(t) >= 200:
                pool.append(t)
random.shuffle(pool)
for t in pool[:1500]:
    rows.append({"text": t[:600], "source": "minicorpus_textbook", "subset": ""})

random.shuffle(rows)
rows = rows[:2000]
with open("data/study/textbook_sample.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", len(rows), "k12", sum(r["source"] == "k12_textbook" for r in rows),
      "mini", sum(r["source"] == "minicorpus_textbook" for r in rows))

"""Prepare labeled-data package for HuggingFace upload."""
from __future__ import annotations

import json
import os
import random
from collections import Counter

OUT = "data/hf_labels"
os.makedirs(OUT, exist_ok=True)

rows = []
for line in open("data/study/labels_80k.jsonl", encoding="utf-8"):
    j = json.loads(line)
    if j.get("score", -1) >= 0:
        rows.append(j)
random.Random(0).shuffle(rows)
n_val = len(rows) // 5
val, train = rows[:n_val], rows[n_val:]

for name, data in (("train", train), ("validation", val), ("all", rows)):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

for src, dst in (
    ("data/study/labels_multi30k.jsonl", "labels_30k_skypile_fineweb_wiki.jsonl"),
    ("data/study/audit_teacher.jsonl", "audit_500_blind.jsonl"),
    ("data/study/gray_recheck.jsonl", "gray_zone_recheck_459.jsonl"),
):
    if os.path.exists(src):
        with open(src, encoding="utf-8") as f, open(os.path.join(OUT, dst), "w", encoding="utf-8") as g:
            for line in f:
                g.write(line)

dist = Counter(r["score"] for r in rows)
stats = {"total": len(rows), "train": len(train), "validation": len(val),
         "score_distribution": {str(k): v for k, v in sorted(dist.items())},
         "prompt": "v3 calibrated (15-year-old / 80% adult common sense)",
         "teacher": "deepseek-flash, thinking disabled, 16 docs/request",
         "sources": ["SkyPile", "FineWeb-2 zh", "Wikipedia zh"],
         "max_chars": 600}
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), ensure_ascii=False, indent=2)
print(json.dumps(stats, ensure_ascii=False))

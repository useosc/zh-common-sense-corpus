"""Dataset QC for the v2 corpus: distributions, overlap, samples.

  python eval/qc_dataset.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import random
import re

import pyarrow.parquet as pq

CJK = re.compile(r"[\u4e00-\u9fff]")


def main() -> None:
    train_files = sorted(glob.glob("data/processed/train-*.parquet"))
    val_files = sorted(glob.glob("data/processed/val-*.parquet"))
    print("train shards", len(train_files), "val shards", len(val_files))

    lens = []
    buckets = {}
    cjk_ratio = []
    samples = {}
    n = 0
    rng = random.Random(0)
    for path in train_files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=5000, columns=["text", "bucket", "source"]):
            texts = batch.column("text").to_pylist()
            bs = batch.column("bucket").to_pylist()
            for t, b in zip(texts, bs):
                n += 1
                buckets[b] = buckets.get(b, 0) + 1
                if len(lens) < 50000:
                    lens.append(len(t))
                    cjk_ratio.append(len(CJK.findall(t)) / max(len(t), 1))
                if b not in samples and len(samples) < 7:
                    samples[b] = t[:300]
                if n >= 300000:
                    break
            if n >= 300000:
                break
        if n >= 300000:
            break

    # train/val overlap on a sample
    def hashes(path, limit=20000):
        out = set()
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for t in batch.column("text").to_pylist():
                out.add(hashlib.blake2b(t.encode(), digest_size=12).hexdigest())
                if len(out) >= limit:
                    return out
        return out

    tr = hashes(train_files[0])
    va = hashes(val_files[0])
    overlap = len(tr & va) / max(len(va), 1)

    lens.sort()
    p = lambda q: lens[int(len(lens) * q)]
    report = {
        "sampled_rows": n,
        "buckets": buckets,
        "len_p10_p50_p90": [p(0.1), p(0.5), p(0.9)],
        "cjk_ratio_mean": round(sum(cjk_ratio) / len(cjk_ratio), 3),
        "val_train_overlap_sample": round(overlap, 4),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    lines = ["# 04 — 数据 QC（v2）", "", "## 统计", "", "```json",
             json.dumps(report, ensure_ascii=False, indent=2), "```", "",
             "## 各层样例", ""]
    for b, s in samples.items():
        lines += [f"### {b}", "", "```", s.replace("\n", " "), "```", ""]
    open("docs/04-qc.md", "w", encoding="utf-8").write("\n".join(lines))
    print("wrote docs/04-qc.md")


if __name__ == "__main__":
    main()

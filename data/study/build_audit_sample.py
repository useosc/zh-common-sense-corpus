"""Blind audit: fresh 500 docs, student scores + teacher recheck.

Step 1: sample fresh docs excluding training labels.
"""
from __future__ import annotations

import json
import random

import pyarrow.parquet as pq

TRAIN = "data/study/labels_multi30k.jsonl"
OUT = "data/study/audit_sample.jsonl"
WANT = {"skypile": 200, "fineweb2": 200, "wikipedia": 100}


def training_keys():
    keys = set()
    with open(TRAIN, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            keys.add(j["text"][:600])
    return keys


def sample_jsonl(path, want, used):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                t = json.loads(line)["text"].strip()
            except Exception:
                continue
            if len(t) < 200 or t[:600] in used:
                continue
            if len(out) < want:
                out.append(t)
            else:
                j = random.randrange(len(out) + 1)
                if j < want:
                    out[j] = t
    return out


def sample_parquet(path, want, used):
    out = []
    pf = pq.ParquetFile(path)
    seen = 0
    for b in pf.iter_batches(batch_size=4096, columns=["text"]):
        for t in b.column("text").to_pylist():
            t = (t or "").strip()
            if len(t) < 200 or t[:600] in used:
                continue
            seen += 1
            if len(out) < want:
                out.append(t)
            else:
                j = random.randrange(seen)
                if j < want:
                    out[j] = t
    return out


def main():
    random.seed(11)
    used = training_keys()
    rows = []
    for kind, path, want in (
        ("skypile", "data/study/skypile_sample.jsonl", WANT["skypile"]),
        ("fineweb2", "data/study/fineweb2_shard.parquet", WANT["fineweb2"]),
        ("wikipedia", "data/study/wiki_zh_shard.parquet", WANT["wikipedia"]),
    ):
        if path.endswith(".jsonl"):
            texts = sample_jsonl(path, want, used)
        else:
            texts = sample_parquet(path, want, used)
        for t in texts:
            rows.append({"text": t, "source": kind})
        print(kind, len(texts))
    random.shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", OUT, len(rows))


if __name__ == "__main__":
    main()

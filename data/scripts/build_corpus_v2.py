"""Build the v2 corpus: merge synthetic slices + filtered web, dedup, duplicate by tier.

Output: data/processed/train.parquet, val.parquet, stats.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

DUP = {"T0": 6, "T1": 3, "T2": 2, "T3": 2, "F2": 2, "F1": 1, "U": 4}


def read_jsonl_gz(path):
    if not os.path.exists(path):
        return
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except Exception:
                continue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", default="data/processed/web_common.parquet")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows: list[tuple[str, str, str]] = []  # text, bucket, source
    for rec in read_jsonl_gz("data/processed/synth.jsonl.gz"):
        rows.append((rec["text"], rec["bucket"], rec["source"]))
    for rec in read_jsonl_gz("data/processed/synth_unknown.jsonl.gz"):
        rows.append((rec["text"], rec["bucket"], rec["source"]))
    if os.path.exists(args.web):
        t = pq.read_table(args.web)
        rows += list(zip(t.column("text").to_pylist(), t.column("bucket").to_pylist(),
                         t.column("source").to_pylist()))
    print("raw rows", len(rows), flush=True)

    seen: set[str] = set()
    dedup: list[tuple[str, str, str]] = []
    for text, bucket, source in rows:
        h = hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        dedup.append((text, bucket, source))
    print("dedup rows", len(dedup), flush=True)

    expanded: list[tuple[str, str, str]] = []
    for text, bucket, source in dedup:
        expanded += [(text, bucket, source)] * DUP.get(bucket, 1)
    rng.shuffle(expanded)
    print("expanded rows", len(expanded), flush=True)

    buckets: dict[str, int] = {}
    chars = 0
    train: list[tuple[str, str, str]] = []
    val: list[tuple[str, str, str]] = []
    for i, item in enumerate(expanded):
        (val if i % args.val_every == 0 else train).append(item)
        buckets[item[1]] = buckets.get(item[1], 0) + 1
        chars += len(item[0])

    for name, data in (("train", train), ("val", val)):
        path = os.path.join(args.out_dir, f"{name}.parquet")
        pq.write_table(pa.table({"text": [x[0] for x in data],
                                 "bucket": [x[1] for x in data],
                                 "source": [x[2] for x in data]}), path, compression="zstd")
        print(name, len(data), "->", path, flush=True)

    stats = {"rows": len(expanded), "train": len(train), "val": len(val),
             "chars": chars, "est_tokens": int(chars / 1.6), "buckets": buckets, "dup": DUP}
    json.dump(stats, open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

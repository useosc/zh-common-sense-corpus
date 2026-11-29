"""Build a UNIQUE v3 corpus: dedup all filtered parts + synthetic slices.

Stores each document exactly once with bucket/source labels; the trainer does
tier-weighted sampling instead of physical duplication.

Output: data/processed/unique/train-XXXXX.parquet, val-XXXXX.parquet, stats.json
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([("text", pa.string()), ("bucket", pa.string()), ("source", pa.string())])


def read_jsonl_gz(path):
    if not os.path.exists(path):
        return
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except Exception:
                continue


class Writer:
    def __init__(self, out_dir, prefix, rows_per_shard=400_000):
        self.out_dir = out_dir
        self.prefix = prefix
        self.rows = rows_per_shard
        self.idx = 0
        self.n = 0
        self.total = 0
        self.w = None

    def write(self, batch):
        if not batch:
            return
        if self.w is None or self.n >= self.rows:
            if self.w:
                self.w.close()
            self.w = pq.ParquetWriter(os.path.join(self.out_dir, f"{self.prefix}-{self.idx:05d}.parquet"),
                                      SCHEMA, compression="zstd")
            self.idx += 1
            self.n = 0
        self.w.write_table(pa.Table.from_pydict(
            {"text": [r[0] for r in batch], "bucket": [r[1] for r in batch],
             "source": [r[2] for r in batch]}, schema=SCHEMA))
        self.n += len(batch)
        self.total += len(batch)

    def close(self):
        if self.w:
            self.w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="data/processed/part_*.parquet")
    ap.add_argument("--out", default="data/processed/unique")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=20_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for f in glob.glob(os.path.join(args.out, "*.parquet")):
        os.remove(f)

    tr = Writer(args.out, "train")
    va = Writer(args.out, "val", rows_per_shard=100_000)
    seen: set[str] = set()
    stats = {"raw": 0, "unique": 0, "duplicates": 0, "buckets": {}, "sources": {}, "chars": 0}
    buf_tr, buf_va = [], []

    def add(text, bucket, source):
        h = hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()
        if h in seen:
            stats["duplicates"] += 1
            return
        seen.add(h)
        stats["unique"] += 1
        stats["chars"] += len(text)
        stats["buckets"][bucket] = stats["buckets"].get(bucket, 0) + 1
        stats["sources"][source] = stats["sources"].get(source, 0) + 1
        (buf_va if int(h[:8], 16) % args.val_every == 0 else buf_tr).append((text, bucket, source))

    def flush(force=False):
        nonlocal buf_tr, buf_va
        if force or len(buf_tr) + len(buf_va) >= args.batch:
            tr.write(buf_tr)
            va.write(buf_va)
            buf_tr, buf_va = [], []

    for path in sorted(glob.glob(args.parts)):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=5000, columns=["text", "bucket", "source"]):
            for t, b, s in zip(batch.column("text").to_pylist(), batch.column("bucket").to_pylist(),
                               batch.column("source").to_pylist()):
                stats["raw"] += 1
                add(t, b, s)
            flush()
        print("processed", path, flush=True)

    for rec in read_jsonl_gz("data/processed/synth.jsonl.gz"):
        stats["raw"] += 1
        add(rec["text"], rec["bucket"], rec["source"])
        flush()
    for rec in read_jsonl_gz("data/processed/synth_unknown.jsonl.gz"):
        stats["raw"] += 1
        add(rec["text"], rec["bucket"], rec["source"])
        flush()
    flush(force=True)
    tr.close()
    va.close()

    stats.update({"train": tr.total, "val": va.total})
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Build the v2 corpus: merge synthetic slices + filtered web, dedup, duplicate by tier.

Streams to parquet shards (~400k rows each) instead of building one giant table.

Output: data/processed/train-XXXXX.parquet, val-XXXXX.parquet, stats.json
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


class ShardWriter:
    def __init__(self, out_dir: str, prefix: str, rows_per_shard: int = 400_000):
        self.out_dir = out_dir
        self.prefix = prefix
        self.rows_per_shard = rows_per_shard
        self.writer = None
        self.idx = 0
        self.in_shard = 0
        self.total = 0
        self.paths = []

    def _rotate(self):
        if self.writer:
            self.writer.close()
        path = os.path.join(self.out_dir, f"{self.prefix}-{self.idx:05d}.parquet")
        self.writer = pq.ParquetWriter(path, SCHEMA, compression="zstd")
        self.paths.append(path)
        self.idx += 1
        self.in_shard = 0

    def write(self, batch):
        if not batch:
            return
        if self.writer is None or self.in_shard >= self.rows_per_shard:
            self._rotate()
        table = pa.Table.from_pydict(
            {"text": [x[0] for x in batch], "bucket": [x[1] for x in batch],
             "source": [x[2] for x in batch]}, schema=SCHEMA)
        self.writer.write_table(table)
        self.in_shard += len(batch)
        self.total += len(batch)

    def close(self):
        if self.writer:
            self.writer.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", default="data/processed/web_common.parquet")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    for f in os.listdir(args.out_dir):
        if f.startswith(("train-", "val-")) and f.endswith(".parquet"):
            os.remove(os.path.join(args.out_dir, f))

    tr_w = ShardWriter(args.out_dir, "train")
    va_w = ShardWriter(args.out_dir, "val", rows_per_shard=200_000)
    seen: set[str] = set()
    stats = {"raw": 0, "dedup": 0, "kept": 0, "buckets": {}, "chars": 0}
    dup_count = 0

    def add(text, bucket, source):
        nonlocal dup_count
        h = hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()
        if h in seen:
            return
        seen.add(h)
        stats["dedup"] += 1
        # split by unique-document hash so duplicated copies never leak into
        # both train and val
        to_val = int(h[:8], 16) % args.val_every == 0
        for _ in range(DUP.get(bucket, 1)):
            row = (text, bucket, source)
            if to_val:
                pending_val.append(row)
            else:
                pending_train.append(row)
            stats["buckets"][bucket] = stats["buckets"].get(bucket, 0) + 1
            stats["chars"] += len(text)
            dup_count += 1

    def flush(force=False):
        nonlocal pending_train, pending_val
        if force or len(pending_train) + len(pending_val) >= args.batch:
            tr_w.write(pending_train)
            va_w.write(pending_val)
            pending_train, pending_val = [], []

    pending_train: list = []
    pending_val: list = []
    for rec in read_jsonl_gz("data/processed/synth.jsonl.gz"):
        stats["raw"] += 1
        add(rec["text"], rec["bucket"], rec["source"])
        flush()
    for rec in read_jsonl_gz("data/processed/synth_unknown.jsonl.gz"):
        stats["raw"] += 1
        add(rec["text"], rec["bucket"], rec["source"])
        flush()
    if os.path.exists(args.web):
        pf = pq.ParquetFile(args.web)
        for batch in pf.iter_batches(batch_size=10_000, columns=["text", "bucket", "source"]):
            for text, bucket, source in zip(batch.column("text").to_pylist(),
                                            batch.column("bucket").to_pylist(),
                                            batch.column("source").to_pylist()):
                stats["raw"] += 1
                add(text, bucket, source)
            flush()
    flush(force=True)
    tr_w.close()
    va_w.close()

    stats.update({"train": tr_w.total, "val": va_w.total, "rows": tr_w.total + va_w.total,
                  "est_tokens": int(stats["chars"] / 1.6), "dup": DUP})
    json.dump(stats, open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

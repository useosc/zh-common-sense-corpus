"""Build a mid-training corpus: high-quality, instruction-ish text + replay.

  CQIA Q&A rendered as text  +  Wikipedia intros  +  replay from the v3 corpus
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([("text", pa.string())])
random.seed(11)


def flush(buf, path):
    if not buf:
        return
    pq.write_table(pa.Table.from_pydict({"text": buf}, schema=SCHEMA), path, compression="zstd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mid")
    ap.add_argument("--wiki", type=int, default=200_000)
    ap.add_argument("--replay", type=int, default=40_000)
    ap.add_argument("--cqia", type=int, default=40_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for f in glob.glob(os.path.join(args.out, "*.parquet")):
        os.remove(f)

    buf, val, shard = [], [], 0
    total = 0

    def add(text):
        nonlocal buf, val, shard, total
        if not text or len(text) < 60:
            return
        total += 1
        (val if total % 100 == 0 else buf).append(text)
        if len(buf) >= 50_000:
            flush(buf, os.path.join(args.out, f"train-{shard:05d}.parquet"))
            buf, shard = [], shard + 1

    cq = 0
    p = "data/sft_raw/cqia.jsonl"
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if cq >= args.cqia:
                break
            try:
                j = json.loads(line)
            except Exception:
                continue
            instr = (j.get("instruction") or "").strip()
            inp = (j.get("input") or "").strip()
            out = (j.get("output") or "").strip()
            if instr and out:
                q = instr + ("\n" + inp if inp else "")
                add(f"问：{q}\n答：{out}")
                cq += 1

    wiki = replay = 0
    for path in sorted(glob.glob("data/processed/unique/train-*.parquet")):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=["text", "source", "bucket"]):
            texts = batch.column("text").to_pylist()
            sources = batch.column("source").to_pylist()
            buckets = batch.column("bucket").to_pylist()
            for t, s, b in zip(texts, sources, buckets):
                if s == "wikipedia" and wiki < args.wiki:
                    add(t)
                    wiki += 1
                elif b in ("F1", "F2", "T0", "T1") and replay < args.replay and random.random() < 0.01:
                    add(t)
                    replay += 1
        if wiki >= args.wiki and replay >= args.replay:
            break
    flush(buf, os.path.join(args.out, f"train-{shard:05d}.parquet"))
    if val:
        flush(val, os.path.join(args.out, "val-00000.parquet"))
    meta = {"docs": total, "cqia": cq, "wiki": wiki, "replay": replay}
    json.dump(meta, open(os.path.join(args.out, "stats.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

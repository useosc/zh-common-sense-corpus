"""Mix identity data with replay SFT data to avoid forgetting.

  python data/scripts/mix_identity.py --replay 4000 --identity 400
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([("messages", pa.string()), ("n_turns", pa.int32()), ("source", pa.string())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=4000)
    ap.add_argument("--identity", type=int, default=400)
    ap.add_argument("--out", default="data/sft_identity")
    args = ap.parse_args()
    rng = random.Random(7)
    os.makedirs(args.out, exist_ok=True)

    identity = []
    with open("data/identity/identity.jsonl", encoding="utf-8") as f:
        for line in f:
            identity.append(json.loads(line))
    rng.shuffle(identity)
    if len(identity) < args.identity:
        identity = (identity * (args.identity // len(identity) + 1))[: args.identity]
    else:
        identity = identity[: args.identity]

    replay = []
    for path in sorted(glob.glob("data/sft_src/train-*.parquet")):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
            for m in batch.column("messages").to_pylist():
                replay.append(json.loads(m) if isinstance(m, str) else m)
    rng.shuffle(replay)
    replay = replay[: args.replay]

    rows = [json.dumps(m, ensure_ascii=False) for m in replay]
    n_turns = [len(m) for m in replay]
    src = ["replay"] * len(replay)
    for m in identity:
        rows.append(json.dumps(m, ensure_ascii=False))
        n_turns.append(len(m))
        src.append("identity")

    idx = list(range(len(rows)))
    rng.shuffle(idx)
    val = idx[: max(50, len(idx) // 40)]
    train = idx[max(50, len(idx) // 40):]

    def write(sel, name):
        if not sel:
            return
        pq.write_table(pa.Table.from_pydict(
            {"messages": [rows[i] for i in sel], "n_turns": [n_turns[i] for i in sel],
             "source": [src[i] for i in sel]}, schema=SCHEMA),
            os.path.join(args.out, name), compression="zstd")

    write(train, "train-00000.parquet")
    write(val, "val-00000.parquet")
    print("train", len(train), "val", len(val), "identity", len(identity), "replay", len(replay))


if __name__ == "__main__":
    main()

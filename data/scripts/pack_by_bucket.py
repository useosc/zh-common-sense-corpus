"""Tokenize the unique corpus into per-bucket bins for weighted sampling.

Output: data/tokenized_v3/<bucket>_train.bin, <bucket>_val.bin, meta.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

BUCKETS = ["T0", "T1", "T2", "T3", "U", "F2", "F1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/processed/unique")
    ap.add_argument("--out", default="data/tokenized_v3")
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|endoftext|>")

    handles = {}
    counts = {b: {"train": 0, "val": 0} for b in BUCKETS}
    bytes_total = 0

    def get_handle(bucket, split):
        key = (bucket, split)
        if key not in handles:
            handles[key] = open(os.path.join(args.out, f"{bucket}_{split}.bin"), "wb")
        return handles[key]

    for split, pattern in (("train", "train-*.parquet"), ("val", "val-*.parquet")):
        for path in sorted(glob.glob(os.path.join(args.dir, pattern))):
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=512, columns=["text", "bucket"]):
                texts = batch.column("text").to_pylist()
                buckets = batch.column("bucket").to_pylist()
                encs = tok.encode_batch(texts, add_special_tokens=False)
                for e, b, t in zip(encs, buckets, texts):
                    arr = np.asarray(e.ids + [eos], dtype=np.uint16)
                    get_handle(b, split).write(arr.tobytes())
                    counts[b][split] += len(arr)
                    bytes_total += len(t.encode("utf-8"))
            print("done", path, flush=True)

    for f in handles.values():
        f.close()
    meta = {"counts": counts, "vocab_size": tok.get_vocab_size(), "eos_id": eos,
            "bytes_per_token": bytes_total / max(sum(c["train"] + c["val"] for c in counts.values()), 1)}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

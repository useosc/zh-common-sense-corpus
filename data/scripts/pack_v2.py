"""Pack train/val parquet shards into uint16 bins + meta.json."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def encode_files(paths, out_bin: str, tok: Tokenizer, eos: int, batch_docs: int = 512):
    n = 0
    total_bytes = 0
    with open(out_bin, "wb") as f:
        for path in paths:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=batch_docs, columns=["text"]):
                texts = batch.column("text").to_pylist()
                encs = tok.encode_batch(texts, add_special_tokens=False)
                ids = np.concatenate([np.asarray(e.ids + [eos], dtype=np.uint16) for e in encs])
                f.write(ids.tobytes())
                n += len(ids)
                total_bytes += sum(len(t.encode("utf-8")) for t in texts)
    return n, total_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/processed")
    ap.add_argument("--out", default="data/tokenized_v2")
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|endoftext|>")

    train_files = sorted(glob.glob(os.path.join(args.dir, "train-*.parquet")))
    val_files = sorted(glob.glob(os.path.join(args.dir, "val-*.parquet")))
    print(f"train shards={len(train_files)} val shards={len(val_files)}", flush=True)

    n_train, b_train = encode_files(train_files, os.path.join(args.out, "train.bin"), tok, eos)
    n_val, b_val = encode_files(val_files, os.path.join(args.out, "val.bin"), tok, eos)
    tok_sha = hashlib.sha256(open(args.tokenizer, "rb").read()).hexdigest()
    meta = {"tokens_train": int(n_train), "tokens_val": int(n_val),
            "tokenizer_sha256": tok_sha,
            "tokens": int(n_train + n_val),
            "bytes_per_token": (b_train + b_val) / max(n_train + n_val, 1),
            "vocab_size": tok.get_vocab_size(), "eos_id": eos}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

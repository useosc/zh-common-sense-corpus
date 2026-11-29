"""Tokenize a corpus into train.bin / val.bin (uint16) + meta.json.

Streams in batches and writes incrementally: encoding all documents at once
would hold ~200M Python ints in memory and thrash.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

import numpy as np
from tokenizers import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/corpus_common.jsonl.gz")
    ap.add_argument("--out", default="data/tokenized_common")
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|endoftext|>")

    ft = open(os.path.join(args.out, "train.bin"), "wb")
    fv = open(os.path.join(args.out, "val.bin"), "wb")
    n_train = n_val = total_bytes = docs = 0
    buf: list[str] = []
    start_idx = 0

    def flush():
        nonlocal n_train, n_val, start_idx
        for i, e in enumerate(tok.encode_batch(buf, add_special_tokens=False)):
            arr = np.asarray(e.ids + [eos], dtype=np.uint16)
            if (start_idx + i) % args.val_every == 0:
                fv.write(arr.tobytes())
                n_val += len(arr)
            else:
                ft.write(arr.tobytes())
                n_train += len(arr)
        start_idx += len(buf)

    with gzip.open(args.corpus, "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            buf.append(t)
            docs += 1
            total_bytes += len(t.encode("utf-8"))
            if len(buf) >= args.batch:
                flush()
                buf = []
                if docs % 50_000 == 0:
                    print(f"docs={docs} train={n_train/1e6:.1f}M val={n_val/1e6:.1f}M", flush=True)
    flush()
    ft.close()
    fv.close()

    meta = {"tokens_train": int(n_train), "tokens_val": int(n_val),
            "tokens": int(n_train + n_val), "docs": docs,
            "bytes_per_token": total_bytes / max(n_train + n_val, 1),
            "vocab_size": tok.get_vocab_size(), "eos_id": eos}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

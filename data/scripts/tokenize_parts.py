"""Tokenize filtered parquet parts into uint16 train/val bins (v4 corpus)."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
import zlib

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

TOK = "tokenizer/artifacts/tokenizer.json"
_tok = None
_eos = 1


def init():
    global _tok, _eos
    _tok = Tokenizer.from_file(TOK)
    vocab = _tok.get_vocab()
    for cand in ("</s>", "<|endoftext|>", "<eos>", "[EOS]", "<|im_end|>"):
        if cand in vocab:
            _eos = vocab[cand]
            break
    else:
        _eos = 1


def work(task):
    path, out_dir, val_pct = task
    name = os.path.basename(path).replace(".parquet", "")
    train_f = open(os.path.join(out_dir, f"frag_train_{name}.bin"), "wb")
    val_f = open(os.path.join(out_dir, f"frag_val_{name}.bin"), "wb")
    n_train = n_val = tok_train = tok_val = 0
    t0 = time.time()
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=2048, columns=["text"]):
        texts = [t for t in b.column("text").to_pylist() if t]
        encs = _tok.encode_batch(texts)
        for text, enc in zip(texts, encs):
            ids = enc.ids
            if _eos is not None:
                ids.append(_eos)
            arr = np.asarray(ids, dtype=np.uint16).tobytes()
            if zlib.crc32(text.encode("utf-8")) % 100 < val_pct:
                val_f.write(arr)
                n_val += 1
                tok_val += len(ids)
            else:
                train_f.write(arr)
                n_train += 1
                tok_train += len(ids)
    train_f.close()
    val_f.close()
    return name, n_train, n_val, tok_train, tok_val, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="data/processed/full")
    ap.add_argument("--out", default="data/processed/v4")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-pct", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frag = os.path.join(args.out, "_frag")
    shutil.rmtree(frag, ignore_errors=True)
    os.makedirs(frag)
    files = sorted(glob.glob(os.path.join(args.parts, "part__*.parquet")))
    print(f"parts {len(files)} workers {args.workers}", flush=True)
    stats = []
    t0 = time.time()
    with mp.Pool(args.workers, initializer=init) as pool:
        for i, r in enumerate(pool.imap_unordered(work, [(p, frag, args.val_pct) for p in files]), 1):
            stats.append(r)
            if i % 20 == 0:
                print(i, "parts", flush=True)
    with open(os.path.join(args.out, "train.bin"), "wb") as out:
        for p in sorted(glob.glob(os.path.join(frag, "frag_train_*.bin"))):
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 64 * 1024 * 1024)
    with open(os.path.join(args.out, "val.bin"), "wb") as out:
        for p in sorted(glob.glob(os.path.join(frag, "frag_val_*.bin"))):
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 64 * 1024 * 1024)
    shutil.rmtree(frag, ignore_errors=True)
    meta = {
        "tokenizer": TOK,
        "tokenizer_sha256": hashlib.sha256(open(TOK, "rb").read()).hexdigest(),
        "vocab_size": 32768, "dtype": "uint16",
        "docs_train": sum(r[1] for r in stats), "docs_val": sum(r[2] for r in stats),
        "tokens_train": sum(r[3] for r in stats), "tokens_val": sum(r[4] for r in stats),
        "parts": len(files), "elapsed_s": round(time.time() - t0),
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

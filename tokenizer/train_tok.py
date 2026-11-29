"""Train a 32k BPE tokenizer on the v2 corpus (parquet shards)."""
from __future__ import annotations

import argparse
import glob
import os

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.normalizers import NFC, Sequence

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/processed")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--out", default="tokenizer/artifacts")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--mb", type=float, default=120)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = [args.corpus] if args.corpus else sorted(glob.glob(os.path.join(args.dir, "train-*.parquet")))
    texts, total = [], 0
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            for t in batch.column("text").to_pylist():
                texts.append(t)
                total += len(t)
            if total >= args.mb * 1_000_000:
                break
        if total >= args.mb * 1_000_000:
            break
    print(f"tokenizer sample: {len(texts)} docs, {total/1e6:.0f}M chars from {len(files)} shards")

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = Sequence([NFC()])
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  min_frequency=2, show_progress=True)
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(os.path.join(args.out, "tokenizer.json"))
    print("vocab", tok.get_vocab_size())


if __name__ == "__main__":
    main()

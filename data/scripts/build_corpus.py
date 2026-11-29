"""Build the final common-sense corpus with frequency-aware duplication.

Tiers (duplication factor models how often a person meets this knowledge):
  T0  survival / daily   x6
  T1  school knowledge   x3
  T2  adult daily life   x2
  T3  general knowledge  x2
  F2  web daily-life     x2
  F1  web general        x1

Usage:
  python data/scripts/build_corpus.py --mode common  --out data/processed/corpus_common.jsonl.gz
  python data/scripts/build_corpus.py --mode base    --out data/processed/corpus_base.jsonl.gz
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random

DUP = {"T0": 6, "T1": 3, "T2": 2, "T3": 2, "F2": 2, "F1": 1}
ORDER = ["F1", "F2", "T3", "T2", "T1", "T0"]  # low -> high, log order for readability


def read_jsonl_gz(path: str):
    if not os.path.exists(path):
        return
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except Exception:
                continue


def load_common(rng: random.Random) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for rec in read_jsonl_gz("data/processed/synth.jsonl.gz"):
        docs.append((rec["bucket"], rec["text"]))
    for rec in read_jsonl_gz("data/processed/web_common.jsonl.gz"):
        docs.append((rec["bucket"], rec["text"]))
    return docs


def load_base(rng: random.Random, target_chars: int) -> list[tuple[str, str]]:
    """Unfiltered web sample of the same size (control group)."""
    docs: list[tuple[str, str]] = []
    chars = 0
    files = sorted(glob.glob("data/sources/skypile/*.jsonl"))
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if chars >= target_chars:
                    break
                try:
                    t = json.loads(line)["text"].strip()
                except Exception:
                    continue
                if 200 <= len(t) <= 2000:
                    docs.append(("F1", t))
                    chars += len(t)
        if chars >= target_chars:
            break
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["common", "base"], default="common")
    ap.add_argument("--out", default="data/processed/corpus_common.jsonl.gz")
    ap.add_argument("--base-chars", type=int, default=180_000_000)
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.mode == "common":
        docs = load_common(rng)
        # sort by tier so low-frequency tiers appear first (helps the tokenizer sample)
        docs.sort(key=lambda x: ORDER.index(x[0]) if x[0] in ORDER else -1)
    else:
        docs = load_base(rng, args.base_chars)

    stats: dict[str, int] = {}
    chars = 0
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for bucket, text in docs:
            for _ in range(DUP.get(bucket, 1)):
                f.write(json.dumps({"text": text, "bucket": bucket}, ensure_ascii=False) + "\n")
                stats[bucket] = stats.get(bucket, 0) + 1
                chars += len(text)
    meta = {"mode": args.mode, "docs": sum(stats.values()), "chars": chars,
            "est_tokens": int(chars / 1.6), "buckets": stats, "dup": DUP}
    json.dump(meta, open(args.out.replace(".jsonl.gz", "_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

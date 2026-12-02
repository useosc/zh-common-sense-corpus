"""Rerank ngram-filtered parts with the fine-tuned bge-reranker (GPU)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "/root/autodl-tmp/bge-rr80k"
MAXLEN = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="data/processed/full")
    ap.add_argument("--out", default="data/processed/reranked")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).cuda().half().eval()

    def run():
        files = sorted(glob.glob(os.path.join(args.parts, "part__*.parquet")))
        todo = []
        for p in files:
            name = os.path.basename(p)
            if not os.path.exists(os.path.join(args.out, name)):
                todo.append(p)
        if not todo:
            return 0
        print(f"todo {len(todo)}", flush=True)
        for p in todo:
            name = os.path.basename(p)
            pf = pq.ParquetFile(p)
            texts, sources, ridges = [], [], []
            for b in pf.iter_batches(batch_size=4096, columns=["text", "source", "ridge"]):
                texts.extend(b.column("text").to_pylist())
                sources.extend(b.column("source").to_pylist())
                ridges.extend(b.column("ridge").to_pylist())
            scores = []
            t0 = time.time()
            with torch.no_grad():
                for i in range(0, len(texts), args.batch):
                    chunk = texts[i:i + args.batch]
                    enc = tok(chunk, truncation=True, max_length=MAXLEN, padding=True,
                              return_tensors="pt").to("cuda")
                    out = model(**enc).logits.squeeze(-1).float().cpu().numpy()
                    scores.extend((out * 4.0).tolist())
            pq.write_table(pa.table({"text": texts, "source": sources,
                                     "ridge": ridges, "rerank": scores}),
                           os.path.join(args.out, name), compression="zstd")
            dt = time.time() - t0
            print(f"{name} docs={len(texts)} {len(texts)/dt:.0f} docs/s {dt:.0f}s", flush=True)
        return len(todo)

    if args.once:
        run()
    else:
        while True:
            n = run()
            if n == 0:
                if os.path.exists("logs/run_v3.log") and "ALL_WAVES_DONE" in open("logs/run_v3.log", encoding="utf-8", errors="ignore").read():
                    print("all done", flush=True)
                    break
                time.sleep(120)


if __name__ == "__main__":
    main()

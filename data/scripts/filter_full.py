"""Score and filter a wave directory with the production filters (multiprocessing).

Keep docs with ridge >= --keep-ridge, store text/source/ridge/p_core as parquet parts,
delete raw files after success.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import time

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VEC_PATH = "classifier/tfidf_char.joblib"
LR_PATH = "classifier/quality_lr.joblib"
RD_PATH = "classifier/quality_ridge.joblib"
CJK = re.compile(r"[\u4e00-\u9fff]")
_v = _rd = None


def init():
    global _v, _rd
    _v = joblib.load(VEC_PATH)
    _rd = joblib.load(RD_PATH)


def iter_docs(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    yield json.loads(line)["text"]
                except Exception:
                    continue
    else:
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=2048, columns=["text"]):
            for t in b.column("text").to_pylist():
                yield t or ""


def work(task):
    path, source, out_dir, keep_ridge = task
    name = os.path.basename(path).replace(".jsonl", "").replace(".parquet", "")
    out = os.path.join(out_dir, f"part__{name}.parquet")
    rows, buf, buf_full = [], [], []
    total = kept = 0
    t0 = time.time()

    def flush():
        nonlocal buf, buf_full
        if not buf:
            return
        X = _v.transform(buf)
        r = _rd.predict(X)
        for t, full, ri in zip(buf, buf_full, r):
            if ri >= keep_ridge:
                rows.append((full, source, float(ri), 0.0))
        buf, buf_full = [], []

    for t in iter_docs(path):
        total += 1
        t = (t or "").strip()
        if len(t) < 80:
            continue
        # long docs are valuable (core rate 22.9% for >4000 chars): keep, truncate for storage
        t = t[:4000]
        if len(CJK.findall(t)) / len(t) < 0.5:
            continue
        buf.append(t[:600])
        buf_full.append(t[:4000])
        if len(buf) >= 512:
            flush()
    flush()
    if rows:
        pq.write_table(pa.table({"text": [x[0] for x in rows], "source": [x[1] for x in rows],
                                 "ridge": [x[2] for x in rows], "p_core": [x[3] for x in rows]}),
                       out, compression="zstd")
        kept = len(rows)
        try:
            os.remove(path)
        except OSError:
            pass
    return os.path.basename(path), total, kept, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/sources/wave")
    ap.add_argument("--out", default="data/processed/full")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--keep-ridge", type=float, default=1.5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.dir, "*.jsonl")) + glob.glob(os.path.join(args.dir, "*.parquet")))
    print(f"files {len(files)} workers {args.workers}", flush=True)
    tasks = []
    for p in files:
        base = os.path.basename(p)
        source = base.split("__")[0] if "__" in base else "?"
        tasks.append((p, source, args.out, args.keep_ridge))
    total = kept = 0
    t0 = time.time()
    with mp.Pool(args.workers, initializer=init) as pool:
        for i, (name, n, k, dt) in enumerate(pool.imap_unordered(work, tasks), 1):
            total += n
            kept += k
            rate = n / max(dt, 1e-6)
            print(f"[{i}/{len(tasks)}] {name} docs={n} kept={k} {rate:.0f} docs/s {dt:.0f}s", flush=True)
    meta = {"files": len(files), "docs": total, "kept": kept,
            "keep_rate": round(kept / max(total, 1), 4), "elapsed_s": round(time.time() - t0)}
    print(json.dumps(meta))
    with open(os.path.join(args.out, "wave_meta.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()

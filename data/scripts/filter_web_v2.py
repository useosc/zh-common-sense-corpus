"""Filter SkyPile shards into common-sense parquet shards (v2, parallel).

Each worker processes one .jsonl shard and writes a parquet temp file; the main
process concatenates them and optionally deletes the raw shard to save disk.

  python data/scripts/filter_web_v2.py --shards 64 --workers 10 --delete-raw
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
import pyarrow as pa
import pyarrow.parquet as pq

MODEL = "classifier/common_sense_lr.joblib"
TMP = "data/processed/_part"
SENT_RE = re.compile(r"[。！？!?]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NEG_WORDS = ["代码", "函数", "算法", "股票", "基金", "诉讼", "临床", "剂量", "论文", "光刻", "芯片"]
DAILY_WORDS = ["孩子", "家长", "学校", "做饭", "超市", "天气", "感冒", "公交", "地铁", "邻居"]
THRESHOLD = 0.80
_clf = None


def _init():
    global _clf
    _clf = joblib.load(MODEL)


def style_ok(t: str) -> bool:
    n = len(t)
    if not (80 <= n <= 1500):
        return False
    if len(CJK_RE.findall(t)) / n < 0.5:
        return False
    sents = [s for s in SENT_RE.split(t) if s.strip()]
    if not sents:
        return False
    if sum(len(s) for s in sents) / len(sents) > 50:
        return False
    if sum(w in t for w in NEG_WORDS) >= 2:
        return False
    return True


def work(path: str):
    idx = os.path.basename(path).replace(".jsonl", "")
    out_path = f"{TMP}_{idx}.parquet"
    kept, seen, chars = 0, 0, 0
    batch: list[str] = []
    texts: list[str] = []
    buckets: list[str] = []
    scores: list[float] = []
    t0 = time.time()

    def flush():
        nonlocal kept, chars
        if not batch:
            return
        probs = _clf.predict_proba([b[:800] for b in batch])[:, 1]
        for txt, p in zip(batch, probs):
            if p >= THRESHOLD:
                texts.append(txt)
                buckets.append("F2" if any(w in txt for w in DAILY_WORDS) else "F1")
                scores.append(float(p))
                kept += 1
                chars += len(txt)
        batch.clear()

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                t = json.loads(line)["text"].strip()
            except Exception:
                continue
            seen += 1
            if style_ok(t):
                batch.append(t)
                if len(batch) >= 1024:
                    flush()
    flush()
    if texts:
        pq.write_table(pa.table({"text": texts, "bucket": buckets, "source": ["skypile"] * len(texts),
                                 "p": scores}), out_path, compression="zstd")
    else:
        out_path = ""
    dt = time.time() - t0
    return path, out_path, seen, kept, chars, round(dt, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/sources/skypile")
    ap.add_argument("--out", default="data/processed/web_common.parquet")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--delete-raw", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.jsonl")))
    files = [f for f in files if os.path.getsize(f) > 100_000_000]
    print(f"{len(files)} shards, {sum(os.path.getsize(f) for f in files)/1e9:.1f} GB", flush=True)
    os.makedirs("data/processed", exist_ok=True)

    total_kept = total_seen = total_chars = 0
    tables = []
    with mp.Pool(args.workers, initializer=_init) as pool:
        for path, out_path, seen, kept, chars, dt in pool.imap_unordered(work, files):
            total_seen += seen
            total_kept += kept
            total_chars += chars
            if out_path:
                tables.append(out_path)
            print(f"{os.path.basename(path)} seen={seen} kept={kept} {dt}s", flush=True)
            if args.delete_raw:
                try:
                    os.remove(path)
                except OSError:
                    pass

    print(f"merging {len(tables)} parquet files", flush=True)
    writer = None
    for t in tables:
        table = pq.read_table(t)
        if writer is None:
            writer = pq.ParquetWriter(args.out, table.schema, compression="zstd")
        writer.write_table(table)
        os.remove(t)
    if writer:
        writer.close()

    meta = {"shards": len(files), "seen": total_seen, "kept": total_kept,
            "chars": total_chars, "keep_rate": round(total_kept / max(total_seen, 1), 4),
            "est_tokens": int(total_chars / 1.6), "threshold": THRESHOLD}
    json.dump(meta, open("data/processed/web_common_meta.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

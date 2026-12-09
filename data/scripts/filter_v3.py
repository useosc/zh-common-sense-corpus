"""v3 filter: SkyPile / FineWeb-2 / Wikipedia -> common-sense parquet parts.

Tags each kept doc with source and bucket (F2 daily-life, F1 general).
Deletes the raw file after a successful part is written (disk saving).
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import re

import joblib
import pyarrow as pa
import pyarrow.parquet as pq

MODEL = "classifier/common_sense_lr.joblib"
TMP = "data/processed/part"
SENT_RE = re.compile(r"[。！？!?]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NEG_WORDS = ["代码", "函数", "算法", "股票", "基金", "诉讼", "临床", "剂量", "论文", "光刻", "芯片"]
DAILY_WORDS = ["孩子", "家长", "学校", "做饭", "超市", "天气", "感冒", "公交", "地铁", "邻居",
               "米饭", "菜", "睡觉", "洗手", "医院", "老师", "同学", "过年", "中秋"]
_clf = None


def _init():
    global _clf
    _clf = joblib.load(MODEL)


def style_ok(t: str, max_sent: float, max_len: int) -> bool:
    n = len(t)
    if not n <= max_len:  # quality comes from ridge; no length floor
        return False
    if len(CJK_RE.findall(t)) / n < 0.5:
        return False
    sents = [s for s in SENT_RE.split(t) if s.strip()]
    if not sents:
        return False
    if sum(len(s) for s in sents) / len(sents) > max_sent:
        return False
    if sum(w in t for w in NEG_WORDS) >= 2:
        return False
    return True


def iter_texts(path: str):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    yield json.loads(line)["text"]
                except Exception:
                    continue
    else:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            for t in batch.column("text").to_pylist():
                if t:
                    yield t


def work(task):
    path, source, max_sent, max_len, threshold = task
    idx = os.path.basename(path).replace(".jsonl", "").replace(".parquet", "")
    out_path = f"{TMP}_{source}_{idx}.parquet"
    kept_rows = []
    texts, buckets = [], []
    seen = 0

    def flush():
        if not texts:
            return
        probs = _clf.predict_proba([t[:800] for t in texts])[:, 1]
        for t, b, p in zip(texts, buckets, probs):
            if p >= threshold:
                kept_rows.append((t, b, source, float(p)))
        texts.clear()
        buckets.clear()

    for t in iter_texts(path):
        seen += 1
        t = t.strip()
        if style_ok(t, max_sent, max_len):
            texts.append(t)
            buckets.append("F2" if any(w in t for w in DAILY_WORDS) else "F1")
            if len(texts) >= 1024:
                flush()
    flush()

    if kept_rows:
        pq.write_table(pa.table({"text": [r[0] for r in kept_rows],
                                 "bucket": [r[1] for r in kept_rows],
                                 "source": [r[2] for r in kept_rows],
                                 "p": [r[3] for r in kept_rows]}),
                       out_path, compression="zstd")
    return path, out_path if kept_rows else "", seen, len(kept_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--delete-raw", action="store_true")
    args = ap.parse_args()

    tasks = []
    for p in sorted(glob.glob("data/sources/skypile/*.jsonl")):
        tasks.append((p, "skypile", 50, 1500, args.threshold))
    for p in sorted(glob.glob("data/sources/fineweb2/*.parquet")):
        tasks.append((p, "fineweb2", 55, 1500, args.threshold))
    for p in sorted(glob.glob("data/sources/wikipedia/*.parquet")):
        tasks.append((p, "wikipedia", 90, 3000, args.threshold - 0.05))
    print(f"{len(tasks)} files", flush=True)

    total_seen = total_kept = 0
    with mp.Pool(args.workers, initializer=_init) as pool:
        for path, out, seen, kept in pool.imap_unordered(work, tasks):
            total_seen += seen
            total_kept += kept
            print(f"{os.path.basename(path)} seen={seen} kept={kept}", flush=True)
            if args.delete_raw and out:
                try:
                    os.remove(path)
                except OSError:
                    pass

    meta = {"seen": total_seen, "kept": total_kept,
            "keep_rate": round(total_kept / max(total_seen, 1), 4)}
    json.dump(meta, open("data/processed/filter_v3_meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

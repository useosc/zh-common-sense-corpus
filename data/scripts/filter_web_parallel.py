"""Parallel web filtering: one process per SkyPile shard, then concatenate gzip members."""
from __future__ import annotations

import argparse
import gzip
import glob
import json
import multiprocessing as mp
import os
import re

import joblib

SENT_RE = re.compile(r"[。！？!?]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NEG_WORDS = ["代码", "函数", "算法", "股票", "基金", "诉讼", "临床", "剂量", "论文", "光刻", "芯片"]
DAILY_WORDS = ["孩子", "家长", "学校", "做饭", "超市", "天气", "感冒", "公交", "地铁", "邻居"]
MODEL = "classifier/common_sense_lr.joblib"
TMP = "data/processed/_web_part"
THRESHOLD = 0.80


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


def work(args):
    idx, path, max_docs = args
    clf = joblib.load(MODEL)
    out_path = f"{TMP}{idx}.jsonl.gz"
    kept = seen = chars = 0
    batch = []
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=1) as out, \
            open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if kept >= max_docs:
                break
            try:
                t = json.loads(line)["text"].strip()
            except Exception:
                continue
            seen += 1
            if not style_ok(t):
                continue
            batch.append(t)
            if len(batch) >= 1024:
                probs = clf.predict_proba([b[:800] for b in batch])[:, 1]
                for txt, p in zip(batch, probs):
                    if p >= THRESHOLD:
                        bucket = "F2" if any(w in txt for w in DAILY_WORDS) else "F1"
                        out.write(json.dumps({"text": txt, "bucket": bucket, "source": "skypile",
                                              "p": round(float(p), 4)}, ensure_ascii=False) + "\n")
                        kept += 1
                        chars += len(txt)
                batch = []
        if batch:
            probs = clf.predict_proba([b[:800] for b in batch])[:, 1]
            for txt, p in zip(batch, probs):
                if p >= THRESHOLD:
                    bucket = "F2" if any(w in txt for w in DAILY_WORDS) else "F1"
                    out.write(json.dumps({"text": txt, "bucket": bucket, "source": "skypile",
                                          "p": round(float(p), 4)}, ensure_ascii=False) + "\n")
                    kept += 1
                    chars += len(txt)
    return out_path, seen, kept, chars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skypile", default="data/sources/skypile")
    ap.add_argument("--out", default="data/processed/web_common.jsonl.gz")
    ap.add_argument("--max-docs", type=int, default=600_000)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.skypile, "*.jsonl")))
    files = [f for f in files if os.path.getsize(f) > 10_000_000]
    print("files", files, flush=True)
    jobs = [(i, f, args.max_docs // max(len(files), 1)) for i, f in enumerate(files)]
    with mp.Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(work, jobs)

    with open(args.out, "wb") as out:
        total_kept = total_seen = total_chars = 0
        for path, seen, kept, chars in results:
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            os.remove(path)
            total_kept += kept
            total_seen += seen
            total_chars += chars
    meta = {"seen": total_seen, "kept": total_kept, "chars": total_chars,
            "keep_rate": round(total_kept / max(total_seen, 1), 4),
            "est_tokens": int(total_chars / 1.6), "threshold": THRESHOLD}
    json.dump(meta, open("data/processed/web_common_meta.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

"""Sample kept/dropped docs from one SkyPile shard with the v3 filter."""
from __future__ import annotations

import json
import random
import re
import time

import joblib

CLF = "classifier/common_sense_lr.joblib"
SENT = re.compile(r"[。！？!?]")
CJK = re.compile(r"[\u4e00-\u9fff]")
NEG = ["代码", "函数", "算法", "股票", "基金", "诉讼", "临床", "剂量", "论文", "光刻", "芯片"]
DAILY = ["孩子", "家长", "学校", "做饭", "超市", "天气", "感冒", "公交", "地铁", "邻居",
         "米饭", "菜", "睡觉", "洗手", "医院", "老师", "同学", "过年", "中秋"]


def style_ok(t):
    n = len(t)
    if not (80 <= n <= 1500):
        return False
    if len(CJK.findall(t)) / n < 0.5:
        return False
    sents = [s for s in SENT.split(t) if s.strip()]
    if not sents:
        return False
    if sum(len(s) for s in sents) / len(sents) > 50:
        return False
    if sum(w in t for w in NEG) >= 2:
        return False
    return True


def main():
    clf = joblib.load(CLF)
    kept, dropped, style_drop = [], [], 0
    n = 0
    t0 = time.time()
    with open("data/study/skypile_sample.jsonl", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                t = json.loads(line)["text"].strip()
            except Exception:
                continue
            n += 1
            if not style_ok(t):
                style_drop += 1
                if n < 60000 and len(t) > 100:
                    dropped.append(t) if len(dropped) < 500 else None
                continue
            if n < 60000:
                d = (t, ["F2" if any(w in t for w in DAILY) else "F1"])
                kept.append(t) if len(kept) < 500 else None
            if n >= 60000:
                break
    print("docs", n, "style_pass", n - style_drop, "style_drop", style_drop,
          f"{(time.time()-t0)/n*1000:.2f} ms/doc")

    rng = random.Random(5)
    sample = rng.sample(kept, min(25, len(kept))) + rng.sample(dropped, min(25, len(dropped)))
    labels = ["KEEP"] * 25 + ["DROPPED"] * 25
    probs = clf.predict_proba([t[:800] for t in sample])[:, 1]
    with open("data/study/review.txt", "w", encoding="utf-8") as f:
        for i, (t, lab, p) in enumerate(zip(sample, labels, probs)):
            f.write(f"### {i} {lab} p={p:.3f} len={len(t)}\n{t[:220].replace(chr(10),' ')}\n\n")
    print("wrote review.txt")


if __name__ == "__main__":
    main()

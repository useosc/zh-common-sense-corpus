"""Train the fastText quality student from teacher labels, then compare/evaluate.

  pip install fasttext
  python data/scripts/train_quality_clf.py --labels data/study/labels.jsonl --out data/study/quality.bin
"""
from __future__ import annotations

import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="data/study/quality.bin")
    ap.add_argument("--epoch", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--min-score", type=int, default=3, help="threshold: score >= this is positive")
    args = ap.parse_args()

    import fasttext

    rows = []
    with open(args.labels, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            s = j.get("score", -1)
            if s < 0:
                continue
            rows.append((j["text"].replace("\n", " "), 1 if s >= args.min_score else 0))
    random.Random(0).shuffle(rows)
    n_val = max(100, len(rows) // 10)
    val, train = rows[:n_val], rows[n_val:]

    tmp = args.out + ".train.txt"
    with open(tmp, "w", encoding="utf-8") as f:
        for t, y in train:
            f.write(f"__label__{y} {t}\n")
    model = fasttext.train_supervised(input=tmp, epoch=args.epoch, lr=args.lr,
                                      wordNgrams=2, minCount=2, verbose=1)
    model.save_model(args.out)

    tp = fp = fn = tn = 0
    for t, y in val:
        pred = model.predict(t.replace("\n", " "), k=1)[0][0]
        p = pred == "__label__1"
        tp += p and y == 1
        fp += p and y == 0
        fn += (not p) and y == 1
        tn += (not p) and y == 0
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    acc = (tp + tn) / max(len(val), 1)
    print(json.dumps({"val": len(val), "precision": round(prec, 3), "recall": round(rec, 3),
                      "acc": round(acc, 3), "positive_rate": round((tp + fn) / len(val), 3)},
                     ensure_ascii=False))
    os.remove(tmp)


if __name__ == "__main__":
    main()

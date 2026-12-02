"""Compare quality filters on the DeepSeek-labeled sample.

Metrics: AUC, precision/recall at matched keep rates (10/20/30%).
Models:
  A. char n-gram TF-IDF + LogisticRegression (sklearn, cheap)
  B. existing common-sense LR classifier (joblib)
  C. fastText char n-grams (if package available)
"""
from __future__ import annotations

import json
import random
import sys

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")

ROWS = "data/study/labels_ds5k.jsonl"


def load():
    rows = []
    with open(ROWS, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if j["score"] >= 0:
                rows.append((j["text"], 1 if j["score"] >= 3 else 0))
    random.Random(0).shuffle(rows)
    n_val = max(200, len(rows) // 5)
    return rows[n_val:], rows[:n_val]


def metrics(scores, y, keep_rates=(0.1, 0.2, 0.3)):
    out = {"auc": roc_auc_score(y, scores)}
    order = np.argsort(-np.asarray(scores))
    for kr in keep_rates:
        k = int(len(y) * kr)
        kept = order[:k]
        yk = np.asarray(y)[kept]
        out[f"prec@{int(kr*100)}%"] = round(float(yk.mean()), 3)
        out[f"recall@{int(kr*100)}%"] = round(float(yk.sum() / max(np.asarray(y).sum(), 1)), 3)
    return out


def main():
    train, val = load()
    xtr = [t for t, _ in train]
    ytr = [y for _, y in train]
    xva = [t for t, _ in val]
    yva = [y for _, y in val]
    print("train", len(train), "val", len(val), "pos_rate", round(np.mean(ytr), 3))

    results = {}
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=200000,
                          min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(xtr)
    Xva = vec.transform(xva)
    clf = LogisticRegression(max_iter=2000, C=2.0)
    clf.fit(Xtr, ytr)
    results["char-tfidf-lr"] = metrics(clf.predict_proba(Xva)[:, 1], yva)
    print("char-tfidf-lr", results["char-tfidf-lr"])

    try:
        old = joblib.load("classifier/common_sense_lr.joblib")
        results["old-common-clf"] = metrics(old.predict_proba([t[:800] for t in xva])[:, 1], yva)
        print("old-common-clf", results["old-common-clf"])
    except Exception as e:  # noqa: BLE001
        print("old clf failed", e)

    json.dump(results, open("experiments/filter_compare.json", "w"), indent=2)
    print("wrote experiments/filter_compare.json")


if __name__ == "__main__":
    main()

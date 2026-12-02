"""Train and save the production quality filters (LR for core, Ridge for junk).

  python data/scripts/train_final_filters.py

Outputs (classifier/):
  tfidf_char.joblib           char 2-4 gram vectorizer
  quality_lr.joblib           P(score>=3) for core selection
  quality_ridge.joblib        regression prediction of score 0-4
  meta.json                   metrics on holdout, thresholds, training info
"""
from __future__ import annotations

import json
import random
import time

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

LABELS = "data/study/labels_multi30k.jsonl"
OUT = "classifier"


def main():
    rows = []
    with open(LABELS, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if j.get("score", -1) >= 0:
                rows.append((j["text"], j["score"]))
    random.Random(0).shuffle(rows)
    n_val = max(500, len(rows) // 10)
    val, train = rows[:n_val], rows[n_val:]

    def fit_eval(tr, va):
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=300000,
                              min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform([t for t, _ in tr])
        Xva = vec.transform([t for t, _ in va])
        ytr = np.array([s for _, s in tr])
        yva = np.array([s for _, s in va])
        lr = LogisticRegression(max_iter=2000, C=2.0).fit(Xtr, (ytr >= 3).astype(int))
        rd = Ridge(alpha=1.0).fit(Xtr, ytr)
        p = lr.predict_proba(Xva)[:, 1]
        r = rd.predict(Xva)
        metrics = {
            "auc_core3": float(roc_auc_score((yva >= 3).astype(int), p)),
            "auc_core2": float(roc_auc_score((yva >= 2).astype(int), p)),
            "ridge_spearman": float(spearmanr(r, yva).statistic),
            "ridge_auc_core2": float(roc_auc_score((yva >= 2).astype(int), r)),
        }
        return vec, lr, rd, metrics

    t0 = time.time()
    vec, lr, rd, metrics = fit_eval(train, val)
    print("holdout", json.dumps(metrics), flush=True)

    # refit on all data for production, keeping the same vectorizer vocabulary
    Xall = vec.transform([t for t, _ in rows])
    yall = np.array([s for _, s in rows])
    lr.fit(Xall, (yall >= 3).astype(int))
    rd.fit(Xall, yall)

    import os
    os.makedirs(OUT, exist_ok=True)
    joblib.dump(vec, f"{OUT}/tfidf_char.joblib")
    joblib.dump(lr, f"{OUT}/quality_lr.joblib")
    joblib.dump(rd, f"{OUT}/quality_ridge.joblib")

    # throughput
    sample = [t for t, _ in rows[:500]]
    X = vec.transform(sample)
    ts = time.time()
    lr.predict_proba(X)
    dt = time.time() - ts
    meta = {
        "labels": LABELS, "n_train": len(train), "n_val": len(val),
        "score_distribution": {int(k): int(v) for k, v in
                               zip(*np.unique(yall, return_counts=True))},
        "holdout": metrics,
        "throughput_docs_per_s": round(len(sample) / dt, 1),
        "train_time_s": round(time.time() - t0, 1),
        "trained_on": "prompt v3 multi-source labels",
    }
    json.dump(meta, open(f"{OUT}/meta.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

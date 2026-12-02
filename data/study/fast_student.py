"""Train a faster n-gram student (2-3 grams, 100k features) and benchmark."""
from __future__ import annotations

import json
import random
import time

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

rows = []
for line in open("data/study/labels_80k.jsonl", encoding="utf-8"):
    j = json.loads(line)
    if j.get("score", -1) >= 0:
        rows.append((j["text"], j["score"]))
random.Random(0).shuffle(rows)
n_val = len(rows) // 5
val, train = rows[:n_val], rows[n_val:]

for tag, ngram, feats in (("2-4/300k", (2, 4), 300000), ("2-3/100k", (2, 3), 100000)):
    vec = TfidfVectorizer(analyzer="char", ngram_range=ngram, max_features=feats, min_df=2, sublinear_tf=True)
    t0 = time.time()
    Xtr = vec.fit_transform([t for t, _ in train])
    rd = Ridge(alpha=1.0).fit(Xtr, [s for _, s in train])
    train_s = time.time() - t0
    Xva = vec.transform([t for t, _ in val])
    y = np.array([s for _, s in val])
    p = rd.predict(Xva)
    order = np.argsort(-p)
    k = int(len(y) * 0.10)
    res = {"ngram": ngram, "features": len(vec.get_feature_names_out()),
           "auc_core3": round(float(roc_auc_score((y >= 3).astype(int), p)), 4),
           "auc_core2": round(float(roc_auc_score((y >= 2).astype(int), p)), 4),
           "spearman": round(float(spearmanr(p, y).statistic), 4),
           "keep10_core": round(float((y[order[:k]] >= 3).mean()), 4),
           "train_s": round(train_s, 1)}
    # scoring throughput
    sample = [t for t, _ in val[:1000]]
    Xs = vec.transform(sample)
    t0 = time.time()
    rd.predict(Xs)
    res["docs_per_s"] = round(1000 / (time.time() - t0))
    print(json.dumps(res, ensure_ascii=False), flush=True)

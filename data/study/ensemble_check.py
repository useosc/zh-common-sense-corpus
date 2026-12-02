"""Check whether ensembling LR + Ridge improves ranking (Spearman/AUC/keep10)."""
import json
import random

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

rows = []
for line in open("data/study/labels_multi30k.jsonl", encoding="utf-8"):
    j = json.loads(line)
    if j.get("score", -1) >= 0:
        rows.append((j["text"], j["score"]))
random.Random(0).shuffle(rows)
n_val = len(rows) // 5
val, train = rows[:n_val], rows[n_val:]
vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=300000, min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform([t for t, _ in train])
Xva = vec.transform([t for t, _ in val])
ytr = np.array([s for _, s in train])
yva = np.array([s for _, s in val])
lr = LogisticRegression(max_iter=2000, C=2.0).fit(Xtr, (ytr >= 3).astype(int))
rd = Ridge(alpha=1.0).fit(Xtr, ytr)
p = lr.predict_proba(Xva)[:, 1]
r = rd.predict(Xva)


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def report(name, s):
    out = {"spearman": round(float(spearmanr(s, yva).statistic), 3),
           "auc_core3": round(float(roc_auc_score((yva >= 3).astype(int), s)), 3),
           "auc_core2": round(float(roc_auc_score((yva >= 2).astype(int), s)), 3)}
    order = np.argsort(-s)
    k = int(len(yva) * 0.10)
    out["keep10_core"] = round(float((yva[order[:k]] >= 3).mean()), 3)
    print(name, out)


report("lr", p)
report("ridge", r)
report("ensemble", z(p) + z(r))
report("0.7ridge+0.3lr", 0.7 * z(r) + 0.3 * z(p))

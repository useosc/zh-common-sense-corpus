"""Compare binary LR vs regression student on teacher scores."""
from __future__ import annotations

import json
import random

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

rows = []
with open("data/study/labels_multi30k.jsonl", encoding="utf-8") as f:
    for line in f:
        j = json.loads(line)
        if j.get("score", -1) >= 0:
            rows.append((j["text"], j["score"], j.get("source", "")))
random.Random(0).shuffle(rows)
n_val = max(500, len(rows) // 5)
val, train = rows[:n_val], rows[n_val:]
xtr = [t for t, _, _ in train]
xva = [t for t, _, _ in val]
ytr = np.array([s for _, s, _ in train])
yva = np.array([s for _, s, _ in val])

vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=300000, min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform(xtr)
Xva = vec.transform(xva)

out = {}
for name, model in (("lr_binary", LogisticRegression(max_iter=2000, C=2.0)),
                    ("ridge", Ridge(alpha=1.0))):
    if name == "lr_binary":
        model.fit(Xtr, (ytr >= 3).astype(int))
        s = model.predict_proba(Xva)[:, 1]
    else:
        model.fit(Xtr, ytr)
        s = model.predict(Xva)
    order = np.argsort(-s)
    m = {"auc_core3": float(roc_auc_score((yva >= 3).astype(int), s)),
         "auc_core2": float(roc_auc_score((yva >= 2).astype(int), s)),
         "spearman": float(spearmanr(s, yva).statistic)}
    for kr in (0.10, 0.15, 0.25, 0.35, 0.47):
        k = int(len(yva) * kr)
        kept = order[:k]
        core = (yva[kept] >= 3).mean()
        supp = (yva[kept] >= 2).mean()
        m[f"keep_{int(kr*100)}"] = {"core_prec": round(float(core), 3),
                                    "sup_prec": round(float(supp), 3),
                                    "core_lift": round(float(core / (yva >= 3).mean()), 2)}
    out[name] = m
    print(name, json.dumps(m, ensure_ascii=False))
json.dump(out, open("experiments/filter_student_compare.json", "w"), ensure_ascii=False, indent=2)

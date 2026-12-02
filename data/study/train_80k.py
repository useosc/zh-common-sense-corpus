"""Train students on 30k+50k combined labels and compare with 30k-only."""
from __future__ import annotations

import json
import random

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

FILES = ["data/study/labels_multi30k.jsonl",
         "data/study/labels_extra50k.jsonl",
         "data/study/extra50k_failed_labels.jsonl",
         "data/study/extra50k_failed2_labels.jsonl"]


def load():
    seen, rows = set(), []
    for p in FILES:
        try:
            f = open(p, encoding="utf-8")
        except FileNotFoundError:
            continue
        for line in f:
            j = json.loads(line)
            s = j.get("score", -1)
            if s < 0:
                continue
            key = j["text"][:600]
            if key in seen:
                continue
            seen.add(key)
            rows.append((j["text"], s))
    return rows


def evaluate(train, val):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=300000, min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform([t for t, _ in train])
    Xva = vec.transform([t for t, _ in val])
    ytr = np.array([s for _, s in train])
    yva = np.array([s for _, s in val])
    lr = LogisticRegression(max_iter=2000, C=2.0).fit(Xtr, (ytr >= 3).astype(int))
    rd = Ridge(alpha=1.0).fit(Xtr, ytr)
    p = lr.predict_proba(Xva)[:, 1]
    r = rd.predict(Xva)
    res = {}
    for name, s in (("lr", p), ("ridge", r)):
        out = {"auc_core3": round(float(roc_auc_score((yva >= 3).astype(int), s)), 4),
               "auc_core2": round(float(roc_auc_score((yva >= 2).astype(int), s)), 4),
               "spearman": round(float(spearmanr(s, yva).statistic), 4)}
        order = np.argsort(-s)
        for kr in (0.10, 0.25):
            k = int(len(yva) * kr)
            out[f"keep{int(kr*100)}_core"] = round(float((yva[order[:k]] >= 3).mean()), 4)
            out[f"keep{int(kr*100)}_sup"] = round(float((yva[order[:k]] >= 2).mean()), 4)
        res[name] = out
    res["n_train"] = len(train)
    res["n_val"] = len(val)
    res["core_rate"] = round(float((yva >= 3).mean()), 4)
    return res


def main():
    rows = load()
    random.Random(0).shuffle(rows)
    n_val = max(1000, len(rows) // 5)
    val, train = rows[:n_val], rows[n_val:]
    print("total", len(rows), "train", len(train), "val", len(val))
    res = evaluate(train, val)
    print(json.dumps(res, indent=2))
    json.dump(res, open("experiments/filter_80k_compare.json", "w"), indent=2)


if __name__ == "__main__":
    main()

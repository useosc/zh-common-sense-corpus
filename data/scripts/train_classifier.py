"""Train the common-sense vs specialised-text classifier (char n-gram TF-IDF + LR)."""
from __future__ import annotations

import argparse
import json
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", default="data/processed/seed")
    ap.add_argument("--out", default="classifier/common_sense_lr.joblib")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    pos = [l.strip() for l in open(os.path.join(args.seed_dir, "pos.txt"), encoding="utf-8") if l.strip()]
    neg = [l.strip() for l in open(os.path.join(args.seed_dir, "neg.txt"), encoding="utf-8") if l.strip()]
    print("pos", len(pos), "neg", len(neg))
    X = [t[:800] for t in pos + neg]
    y = [1] * len(pos) + [0] * len(neg)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.1, random_state=0, stratify=y)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2),
                                  max_features=100_000, min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    pipe.fit(Xtr, ytr)
    print(classification_report(yte, pipe.predict(Xte), digits=3))
    joblib.dump(pipe, args.out, compress=3)

    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    lr: LogisticRegression = pipe.named_steps["lr"]
    names = vec.get_feature_names_out()
    order = lr.coef_[0].argsort()
    json.dump({"pos": [(names[i], round(float(lr.coef_[0][i]), 3)) for i in order[-25:][::-1]],
               "neg": [(names[i], round(float(lr.coef_[0][i]), 3)) for i in order[:25]]},
              open("classifier/coefficients.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

"""Train a char n-gram ridge quality scorer and filter mid-training text."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

LABELS = "data/hf_labels/all.jsonl"
MID_DIR = "data/mid_src"
OUT_DIR = "data/mid_clean"


def main():
    rows = []
    for line in open(LABELS, encoding="utf-8"):
        d = json.loads(line)
        t = d.get("text") or ""
        if t:
            rows.append((t[:600], float(d["score"])))
    print("labels", len(rows))
    texts = [t for t, _ in rows]
    y = np.array([s for _, s in rows])

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), max_features=200_000,
                          min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    model = Ridge(alpha=1.0).fit(X, y)
    print("student trained")

    os.makedirs(OUT_DIR, exist_ok=True)
    total = kept = 0
    for name in sorted(os.listdir(MID_DIR)):
        if not name.endswith(".parquet"):
            continue
        df = pd.read_parquet(os.path.join(MID_DIR, name))
        if "text" not in df.columns:
            print("skip", name, df.columns)
            continue
        txt = df["text"].astype(str).str.slice(0, 600).tolist()
        pred = model.predict(vec.transform(txt))
        keep = pred >= 2.0
        total += len(df)
        kept += int(keep.sum())
        out = df[keep].copy()
        out["ridge"] = pred[keep].round(3)
        out.to_parquet(os.path.join(OUT_DIR, name), index=False)
        print(name, len(df), "->", len(out))
    print("total", total, "kept", kept, f"{kept/max(total,1):.1%}")


if __name__ == "__main__":
    main()

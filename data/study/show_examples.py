import json

import joblib

vec = joblib.load("classifier/tfidf_char.joblib")
lr = joblib.load("classifier/quality_lr.joblib")
rd = joblib.load("classifier/quality_ridge.joblib")

rows = [json.loads(l) for l in open("data/study/examples.jsonl", encoding="utf-8")]
X = vec.transform([r["text"] for r in rows])
p = lr.predict_proba(X)[:, 1]
r = rd.predict(X)

lines = []
for row, pi, ri in zip(rows, p, r):
    keep = "KEEP" if pi >= 0.5 else "drop"
    if ri >= 2.5:
        tier = "core"
    elif ri >= 1.5:
        tier = "supp"
    else:
        tier = "junk"
    snippet = row["text"][:80].replace("\n", " ")
    lines.append(f"| {row['score']} | {row['source']} | {pi:.2f} | {ri:.2f} | {tier}/{keep} | {snippet} |")

open("data/study/examples_table.md", "w", encoding="utf-8").write(
    "| 老师分 | 来源 | P(core) | 回归分 | 判定 | 片段 |\n|---|---|---|---|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))

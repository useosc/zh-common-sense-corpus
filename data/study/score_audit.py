import json

import joblib

vec = joblib.load("classifier/tfidf_char.joblib")
lr = joblib.load("classifier/quality_lr.joblib")
rd = joblib.load("classifier/quality_ridge.joblib")

rows = [json.loads(l) for l in open("data/study/audit_sample.jsonl", encoding="utf-8")]
X = vec.transform([r["text"] for r in rows])
p = lr.predict_proba(X)[:, 1]
s = rd.predict(X)
with open("data/study/audit_scored.jsonl", "w", encoding="utf-8") as f:
    for r, pi, si in zip(rows, p, s):
        f.write(json.dumps({"text": r["text"][:600], "source": r["source"],
                            "p_core": round(float(pi), 3), "ridge": round(float(si), 3)},
                           ensure_ascii=False) + "\n")
print("scored", len(rows))

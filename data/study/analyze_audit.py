import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

score = {}
for line in open("data/study/audit_scored.jsonl", encoding="utf-8"):
    j = json.loads(line)
    score[j["text"][:200]] = (j["p_core"], j["ridge"], j["source"])

rows = []
missing = 0
for line in open("data/study/audit_teacher.jsonl", encoding="utf-8"):
    j = json.loads(line)
    key = j["text"][:200]
    if key not in score:
        missing += 1
        continue
    p, r, s = score[key]
    rows.append((j["score"], p, r, s))
print("matched", len(rows), "missing", missing)

y = np.array([r[0] for r in rows])
p = np.array([r[1] for r in rows])
ridge = np.array([r[2] for r in rows])
print("n", len(rows), "teacher core", round(float((y >= 3).mean()), 3),
      "teacher >=2", round(float((y >= 2).mean()), 3))
print("spearman", round(float(spearmanr(ridge, y).statistic), 3),
      "auc_core3", round(float(roc_auc_score((y >= 3).astype(int), ridge)), 3),
      "auc_core2", round(float(roc_auc_score((y >= 2).astype(int), ridge)), 3))

for name, keep in (("ridge>=2.0", ridge >= 2.0),
                   ("ridge>=1.5", ridge >= 1.5),
                   ("p_core>=0.5", p >= 0.5),
                   ("p_core>=0.3", p >= 0.3)):
    k = int(keep.sum())
    if k == 0:
        continue
    print(f"{name}: keep {k}/{len(rows)} ({k/len(rows):.0%}) "
          f"prec>=2 {np.mean(y[keep] >= 2):.3f} prec>=3 {np.mean(y[keep] >= 3):.3f} "
          f"junk_leak {np.mean(y[keep] <= 1):.3f} "
          f"core_recall {np.sum((y >= 3) & keep) / max(np.sum(y >= 3), 1):.3f} "
          f"supp_recall {np.sum((y >= 2) & keep) / max(np.sum(y >= 2), 1):.3f}")

for s in ("skypile", "fineweb2", "wikipedia"):
    idx = [i for i, r in enumerate(rows) if r[3] == s]
    if idx:
        print(s, "n", len(idx), "teacher junk", round(float(np.mean(y[idx] <= 1)), 2),
              "kept by ridge>=1.5", round(float(np.mean(ridge[idx] >= 1.5)), 2))

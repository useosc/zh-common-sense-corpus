"""Evaluate the quality student against teacher labels, with threshold analysis.

  python demo/eval_student.py --labels data/study/labels_multi30k.jsonl

Produces:
  experiments/filter_eval.json      machine-readable metrics
  docs/18-filter-validation.md      human-readable report
  data/study/gray_zone.jsonl        uncertain docs for LLM re-check (optional)
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/study/labels_multi30k.jsonl")
    ap.add_argument("--core", type=int, default=3, help="score >= core is positive")
    ap.add_argument("--report", default="docs/18-filter-validation.md")
    args = ap.parse_args()

    rows = []
    with open(args.labels, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if j.get("score", -1) >= 0:
                rows.append((j["text"], j["score"], j.get("source", "")))
    random.Random(0).shuffle(rows)
    n_val = max(500, len(rows) // 5)
    val, train = rows[:n_val], rows[n_val:]
    print("train", len(train), "val", len(val))

    xtr = [t for t, _, _ in train]
    ytr = [1 if s >= args.core else 0 for _, s, _ in train]
    xva = [t for t, _, _ in val]
    yva = np.array([1 if s >= args.core else 0 for _, s, _ in val])
    scores_teacher = np.array([s for _, s, _ in val])

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=300000,
                          min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(xtr)
    Xva = vec.transform(xva)
    clf = LogisticRegression(max_iter=2000, C=2.0)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xva)[:, 1]

    out = {"n_train": len(train), "n_val": len(val), "auc": float(roc_auc_score(yva, p)),
           "positive_rate_teacher": float(yva.mean())}
    print("AUC", round(out["auc"], 4))

    # threshold analysis: fixed keep rates
    order = np.argsort(-p)
    th = {}
    for kr in (0.10, 0.17, 0.25, 0.30, 0.42):
        k = int(len(yva) * kr)
        kept = order[:k]
        yk = yva[kept]
        th[f"keep_{int(kr*100)}pct"] = {
            "precision": round(float(yk.mean()), 3),
            "recall": round(float(yk.sum() / max(yva.sum(), 1)), 3),
            "false_positive": int(k - yk.sum()),
            "false_negative": int(yva.sum() - yk.sum()),
        }
    out["thresholds"] = th

    # score-level confusion matrix at 0.5
    pred = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(yva, pred, labels=[0, 1]).ravel()
    out["at_prob_0.5"] = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                          "precision": round(float(tp / max(tp + fp, 1)), 3),
                          "recall": round(float(tp / max(tp + fn, 1)), 3)}

    # gray zone: student uncertain but teacher says core
    gray = [(t, int(s), float(pr)) for (t, s, _), pr in zip(val, p)]
    uncertain = [g for g in gray if 0.35 <= g[2] <= 0.65]
    random.Random(1).shuffle(uncertain)
    with open("data/study/gray_zone.jsonl", "w", encoding="utf-8") as f:
        for t, s, pr in uncertain[:500]:
            f.write(json.dumps({"text": t, "teacher_score": s, "student_prob": pr}, ensure_ascii=False) + "\n")
    out["gray_zone"] = {"count": len(uncertain), "sampled": min(500, len(uncertain))}

    # teacher score distribution
    dist = Counter(int(s) for _, s, _ in rows)
    out["teacher_distribution"] = dict(sorted(dist.items()))

    json.dump(out, open("experiments/filter_eval.json", "w"), ensure_ascii=False, indent=2)

    lines = ["# 18 — 学生分类器验证", "",
             f"数据：{args.labels}（n={len(rows)}，正例=score≥{args.core}）", "",
             f"- AUC：**{out['auc']:.4f}**",
             f"- 老师正例率：{out['positive_rate_teacher']:.1%}",
             f"- 阈值 0.5 时 precision {out['at_prob_0.5']['precision']}, "
             f"recall {out['at_prob_0.5']['recall']}（tp={tp}, fp={fp}, fn={fn}, tn={tn}）", "",
             "## 按保留率", "", "| 保留 | precision | recall | 误收 | 误杀 |", "|---|---|---|---|---|"]
    for k, v in th.items():
        lines.append(f"| {k.replace('keep_', '').replace('pct', '%')} | {v['precision']} | "
                     f"{v['recall']} | {v['false_positive']} | {v['false_negative']} |")
    lines += ["", "## 老师分数分布", "", str(out["teacher_distribution"]), "",
              f"灰色地带（0.35–0.65）：{out['gray_zone']['count']} 条，已抽样 "
              f"{out['gray_zone']['sampled']} 条到 `data/study/gray_zone.jsonl` 供 LLM 复核"]
    open(args.report, "w", encoding="utf-8").write("\n".join(lines))
    print("wrote", args.report, "and experiments/filter_eval.json")


if __name__ == "__main__":
    main()

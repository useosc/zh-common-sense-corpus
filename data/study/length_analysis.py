"""Analyze doc length vs teacher score to justify length thresholds."""
import json
from collections import defaultdict

lens = {}
for line in open("data/study/multi_sample.jsonl", encoding="utf-8"):
    j = json.loads(line)
    lens[j["text"][:600]] = len(j["text"])

scores = {}
for line in open("data/study/labels_multi30k.jsonl", encoding="utf-8"):
    j = json.loads(line)
    scores[j["text"][:600]] = j["score"]

buckets = [(0, 80), (80, 150), (150, 300), (300, 600), (600, 1000),
           (1000, 2000), (2000, 4000), (4000, 10**9)]
stat = defaultdict(lambda: [0, 0, 0, 0])  # n, core, sup, junk
for k, s in scores.items():
    if s < 0 or k not in lens:
        continue
    L = lens[k]
    for lo, hi in buckets:
        if lo <= L < hi:
            stat[(lo, hi)][0] += 1
            stat[(lo, hi)][1] += s >= 3
            stat[(lo, hi)][2] += s == 2
            stat[(lo, hi)][3] += s <= 1
            break
print(f"{'len bucket':>14} {'n':>7} {'core%':>7} {'supp%':>7} {'junk%':>7}")
for b in buckets:
    n, c, sp, j = stat[b]
    if n:
        print(f"{str(b):>14} {n:>7} {c/n*100:>6.1f}% {sp/n*100:>6.1f}% {j/n*100:>6.1f}%")
# percentiles
import numpy as np
arr = np.array(list(lens.values()))
for q in (1, 5, 10, 25, 50, 75, 90, 95, 99):
    print(f"p{q}: {int(np.percentile(arr, q))}")

import json
from collections import Counter, defaultdict

src = {}
for line in open("data/study/multi_sample.jsonl", encoding="utf-8"):
    j = json.loads(line)
    src[j["text"][:600]] = j["source"]

per = defaultdict(Counter)
for line in open("data/study/labels_multi30k.jsonl", encoding="utf-8"):
    j = json.loads(line)
    s = src.get(j["text"][:600], "?")
    per[s][j["score"]] += 1

for s, c in per.items():
    n = sum(c.values())
    core = c[3] + c[4]
    print(s, "n", n, "core%", round(core / n * 100, 1),
          "supp%", round(c[2] / n * 100, 1),
          "junk%", round((c[0] + c[1]) / n * 100, 1))

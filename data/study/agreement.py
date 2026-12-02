import json
import sys

def load(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        d[j["text"]] = j["score"]
    return d

base = load("data/study/labels_ds5k.jsonl")
for name in ("labels_b8.jsonl", "labels_b16.jsonl", "labels_batch100.jsonl"):
    a = load(f"data/study/{name}")
    common = [t for t in a if t in base]
    exact = sum(a[t] == base[t] for t in common)
    near = sum(abs(a[t] - base[t]) <= 1 for t in common)
    print(f"{name}: common {len(common)} exact {exact/max(len(common),1):.0%} within1 {near/max(len(common),1):.0%}")

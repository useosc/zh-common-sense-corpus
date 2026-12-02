import json

def load(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        d[j["text"]] = j["score"]
    return d

a = load("data/study/labels_batch100.jsonl")
b = load("data/study/labels_ds5k.jsonl")
common = [t for t in a if t in b]
agree = sum(1 for t in common if a[t] == b[t])
near = sum(1 for t in common if abs(a[t] - b[t]) <= 1)
print(f"common {len(common)} exact {agree}/{len(common)} = {agree/max(len(common),1):.2%} "
      f"within1 {near/max(len(common),1):.2%}")
for t in common[:5]:
    print(a[t], b[t], "|", t[:60].replace("\n", " "))

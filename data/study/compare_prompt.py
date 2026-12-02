import json

def load(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        d[j["text"][:600]] = j["score"]
    return d

old = load("data/study/labels_b16.jsonl")
new = load("data/study/labels_prompt2.jsonl")
common = [t for t in new if t in old]
print("common", len(common))
import collections
print("cross tab", collections.Counter((old[t], new[t]) for t in common).most_common(10))
diff = [(old[t], new[t], t) for t in common if old[t] != new[t]]
print("diffs", len(diff))
for o, n, t in diff[:10]:
    print(f"old={o} new={n} | {t[:90]}")

import json
from collections import Counter

def load(p, cut=600):
    d = {}
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        d[j["text"][:cut]] = j["score"]
    return d

old_single = load("data/study/labels_ds5k.jsonl", 900)
old_batch = load("data/study/labels_b16.jsonl")
v2 = load("data/study/labels_prompt2.jsonl")
v3 = load("data/study/labels_prompt3.jsonl")

for name, other in (("old_single", old_single), ("old_batch", old_batch), ("v2", v2)):
    common = [t for t in v3 if t[:600] in other]
    pairs = [(other[t[:600]], v3[t]) for t in common]
    old_core = sum(a >= 3 for a, _ in pairs) / len(pairs)
    new_core = sum(b >= 3 for _, b in pairs) / len(pairs)
    exact = sum(a == b for a, b in pairs) / len(pairs)
    near = sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs)
    print(f"v3 vs {name}: n={len(pairs)} old_core={old_core:.1%} v3_core={new_core:.1%} "
          f"exact={exact:.1%} within1={near:.1%}")
    print("  crosstab", Counter(pairs).most_common(6))

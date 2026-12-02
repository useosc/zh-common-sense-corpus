import json
from collections import Counter

orig = {}
for line in open("data/study/gray_zone.jsonl", encoding="utf-8"):
    j = json.loads(line)
    orig[j["text"]] = (j["teacher_score"], j["student_prob"])

re = {}
for line in open("data/study/gray_recheck.jsonl", encoding="utf-8"):
    j = json.loads(line)
    re[j["text"]] = j["score"]

common = [t for t in re if t in orig]
print("common", len(common))
pairs = [(orig[t][0], re[t], orig[t][1]) for t in common]
print("exact", sum(a == b for a, b, _ in pairs) / len(pairs))
print("within1", sum(abs(a - b) <= 1 for a, b, _ in pairs) / len(pairs))
print("confusion", Counter((a, b) for a, b, _ in pairs).most_common(12))

# teacher stability on core
core_orig = [(a, b, p) for a, b, p in pairs if a >= 3]
print("orig core n", len(core_orig), "recheck core", sum(b >= 3 for _, b, _ in core_orig))
# non-core orig that recheck says core (teacher FN)
noncore = [(a, b, p) for a, b, p in pairs if a < 3]
print("orig noncore n", len(noncore), "recheck core", sum(b >= 3 for _, b, _ in noncore))

"""Pick example docs for showing filter decisions."""
import json
import random

rows = []
src = {}
for line in open("data/study/multi_sample.jsonl", encoding="utf-8"):
    j = json.loads(line)
    src[j["text"][:600]] = j["source"]
for line in open("data/study/labels_multi30k.jsonl", encoding="utf-8"):
    j = json.loads(line)
    rows.append((j["text"], j["score"], src.get(j["text"][:600], "?")))

rng = random.Random(3)
out = []
for score in (0, 1, 2, 3, 4):
    pool = [r for r in rows if r[1] == score]
    rng.shuffle(pool)
    out.extend(pool[:3])
with open("data/study/examples.jsonl", "w", encoding="utf-8") as f:
    for t, s, so in out:
        f.write(json.dumps({"text": t, "score": s, "source": so}, ensure_ascii=False) + "\n")
print("wrote", len(out))

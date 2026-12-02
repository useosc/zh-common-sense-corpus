import json

def load(p, cut=600):
    d = {}
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        d[j["text"][:cut]] = j["score"]
    return d

base = load("data/study/labels_ds5k.jsonl", 900)
new = load("data/study/labels_multi30k.jsonl", 600)
# match by first 600 chars of base
base600 = {}
for t, s in base.items():
    base600[t[:600]] = s
common = [t for t in new if t in base600]
ex = sum(new[t] == base600[t] for t in common)
near = sum(abs(new[t] - base600[t]) <= 1 for t in common)
print("overlap", len(common), "exact", round(ex / max(len(common), 1), 3),
      "within1", round(near / max(len(common), 1), 3))

# cost estimate (off-peak deepseek-flash)
prompt, cached, completion = 11072618, 717952, 65386
miss = prompt - cached
usd = miss * 0.15 / 1e6 + cached * 0.003 / 1e6 + completion * 0.6 / 1e6
print("usd", round(usd, 3), "cny", round(usd * 7.2, 1))

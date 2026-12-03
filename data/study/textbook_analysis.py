import json
from collections import Counter, defaultdict

src = {}
for line in open("data/study/textbook_sample.jsonl", encoding="utf-8"):
    j = json.loads(line)
    src[j["text"][:600]] = j["source"]
per = defaultdict(Counter)
for line in open("data/study/textbook_labels.jsonl", encoding="utf-8"):
    j = json.loads(line)
    s = src.get(j["text"][:600], "?")
    per[s][j["score"]] += 1
for s, c in per.items():
    n = sum(c.values())
    print(s, "n", n, "core%", round((c[3] + c[4]) / n * 100, 1),
          "supp%", round(c[2] / n * 100, 1), "junk%", round((c[0] + c[1]) / n * 100, 1))
    print("  dist", dict(sorted(c.items())))
# show some k12 and minicorpus junk examples
rows = [json.loads(l) for l in open("data/study/textbook_labels.jsonl", encoding="utf-8")]
for target, name in ((1, "junk"), (4, "top")):
    print(f"--- {name} examples ---")
    shown = 0
    for r in rows:
        if r["score"] == target and shown < 4:
            print(src.get(r["text"][:600]), "|", r["text"][:80].replace("\n", " "))
            shown += 1

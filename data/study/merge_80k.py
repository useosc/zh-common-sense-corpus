import json

FILES = ["data/study/labels_multi30k.jsonl",
         "data/study/labels_extra50k.jsonl",
         "data/study/extra50k_failed_labels.jsonl",
         "data/study/extra50k_failed2_labels.jsonl"]
seen, out = set(), []
for p in FILES:
    try:
        f = open(p, encoding="utf-8")
    except FileNotFoundError:
        continue
    for line in f:
        j = json.loads(line)
        if j.get("score", -1) < 0:
            continue
        k = j["text"][:600]
        if k in seen:
            continue
        seen.add(k)
        out.append({"text": j["text"], "score": j["score"]})
with open("data/study/labels_80k.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", len(out))

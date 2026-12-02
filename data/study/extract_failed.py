import json

bad = []
for line in open("data/study/labels_extra50k.jsonl", encoding="utf-8"):
    j = json.loads(line)
    if j.get("score", -1) < 0:
        bad.append({"text": j["text"]})
with open("data/study/extra50k_failed.jsonl", "w", encoding="utf-8") as f:
    for b in bad:
        f.write(json.dumps(b, ensure_ascii=False) + "\n")
print("failed", len(bad))

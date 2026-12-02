import json

ls = [json.loads(l) for l in open("data/study/labels_ds.jsonl", encoding="utf-8")]
ls.sort(key=lambda x: (x["score"], len(x["text"])))
lines = []
for x in ls[:: max(1, len(ls) // 15)]:
    lines.append(f"[{x['score']}] {x['reason'][:40]} | {x['text'][:110].replace(chr(10), ' ')}")
open("data/study/labels_view.txt", "w", encoding="utf-8").write("\n".join(lines))
print("wrote", len(lines))

import json

recs = []
for line in open("checkpoints/v4_1b_local/metrics.jsonl", encoding="utf-8"):
    line = line.strip()
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    if r.get("eval"):
        continue
    recs.append(r)

for r in sorted(recs, key=lambda x: x.get("grad_norm", 0), reverse=True)[:8]:
    print(f"step {r['step']:6d} gn {r['grad_norm']:9.1f} loss {r['loss']:.3f} lr {r['lr']:.2e}")
print("max loss after step 100:", max(r["loss"] for r in recs if r["step"] > 100))
print("last logged:", recs[-1]["step"], recs[-1]["loss"], recs[-1]["grad_norm"])

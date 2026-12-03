import json
import resource
import time

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/root/autodl-tmp/bge-rr")
texts = []
for line in open("/root/autodl-tmp/labels80k.jsonl", encoding="utf-8"):
    texts.append(json.loads(line)["text"][:600])
    if len(texts) >= 10000:
        break


def run(name, fn):
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.time()
    fn()
    wall = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    print(f"{name}: {len(texts)/wall:.0f} docs/s, wall {wall:.2f}s, cpu {cpu:.1f}s, "
          f"cores {cpu/wall:.1f}")


run("sequential", lambda: [tok(t, truncation=True, max_length=512) for t in texts])
run("batch no pad", lambda: tok(texts, truncation=True, padding=False, max_length=512))
run("backend encode_batch", lambda: tok._tokenizer.encode_batch(texts))

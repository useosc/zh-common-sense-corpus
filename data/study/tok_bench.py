import json
import os
import time

from transformers import AutoTokenizer

TOK = "/root/autodl-tmp/bge-rr"
texts = []
for line in open("/root/autodl-tmp/labels80k.jsonl", encoding="utf-8"):
    texts.append(json.loads(line)["text"][:600])
    if len(texts) >= 10000:
        break
print("docs", len(texts))

tok = AutoTokenizer.from_pretrained(TOK)


def bench(name, fn):
    t0 = time.time()
    fn()
    dt = time.time() - t0
    print(f"{name}: {len(texts)/dt:.0f} docs/s, {dt:.1f}s")


def seq():
    for t in texts:
        tok(t, truncation=True, max_length=512)


def batch_call():
    tok(texts, truncation=True, padding="max_length", max_length=512, return_tensors="pt")


def batch_no_pad():
    tok(texts, truncation=True, padding=False, max_length=512, return_tensors=None)


bench("sequential", seq)
bench("batch __call__ (pad 512)", batch_call)
bench("batch __call__ (no pad)", batch_no_pad)

try:
    bt = tok._tokenizer
    bench("backend encode_batch", lambda: bt.encode_batch(texts))
except Exception as e:
    print("backend encode_batch failed", e)

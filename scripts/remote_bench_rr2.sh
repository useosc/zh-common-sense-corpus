#!/usr/bin/env bash
cd /root/autodl-tmp
/root/miniconda3/bin/python - > /root/autodl-tmp/bench_rr.txt 2>/dev/null <<'PY'
import json, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
m = AutoModelForSequenceClassification.from_pretrained('/root/autodl-tmp/bge-rr').cuda().half().eval()
tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/bge-rr')
texts = []
for line in open('/root/autodl-tmp/labels80k.jsonl', encoding='utf-8'):
    texts.append(json.loads(line)['text'][:600])
    if len(texts) >= 256:
        break
for bs in (16, 64):
    batch = texts[:128]
    enc = tok(batch, truncation=True, max_length=512, padding=True, return_tensors='pt').to('cuda')
    with torch.no_grad():
        for i in range(0, 128, bs):
            m(**{k: v[i:i+bs] for k, v in enc.items()})
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, 128, bs):
            m(**{k: v[i:i+bs] for k, v in enc.items()})
    dt = time.time() - t0
    print(f'bs={bs} {128/dt:.1f} docs/s')
PY
cat /root/autodl-tmp/bench_rr.txt

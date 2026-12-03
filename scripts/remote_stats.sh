#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "parquet: $(du -sh data/processed/full | cut -f1)"
echo "parts: $(ls data/processed/full/part__*.parquet 2>/dev/null | wc -l)"
/root/miniconda3/envs/cs/bin/python - <<'PY'
import json
d = k = 0
for l in open('data/processed/full/wave_meta.jsonl'):
    j = json.loads(l)
    d += j['docs']; k += j['kept']
print('raw docs', d, 'kept', k, 'rate', round(k / max(d, 1), 4))
PY
du -sb data/processed/full | cut -f1
tail -2 logs/run_v3.log
pgrep -fc 'train_tok' || echo 0

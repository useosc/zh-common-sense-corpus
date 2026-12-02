#!/usr/bin/env bash
set -uo pipefail
cd /root/autodl-tmp
PY=/root/miniconda3/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export HF_ENDPOINT=https://hf-mirror.com
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn \
  "transformers==4.38.2" sentencepiece scikit-learn scipy 2>&1 | tail -2

if [ ! -f /root/autodl-tmp/bge-rr/pytorch_model.bin ]; then
  $PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("BAAI/bge-reranker-base", local_dir="/root/autodl-tmp/bge-rr",
                      allow_patterns=["*.json", "*.bin", "*.model", "*.txt"])
print("model ok", p)
PY
fi

if [ ! -f /root/autodl-tmp/labels80k.jsonl ]; then
  $PY - <<'PY'
import json
from huggingface_hub import hf_hub_download
for f in ('train.jsonl', 'validation.jsonl'):
    hf_hub_download('hellorobot/zh-common-sense-quality-labels', f, repo_type='dataset',
                    local_dir='/root/autodl-tmp/hf_labels')
rows = []
for f in ('train.jsonl', 'validation.jsonl'):
    for line in open(f'/root/autodl-tmp/hf_labels/{f}', encoding='utf-8'):
        rows.append(json.loads(line))
with open('/root/autodl-tmp/labels80k.jsonl', 'w', encoding='utf-8') as g:
    for r in rows:
        g.write(json.dumps({'text': r['text'], 'score': r['score']}, ensure_ascii=False) + '\n')
print('labels', len(rows))
PY
fi

cp -f /root/autodl-tmp/zh-common-sense-corpus/data/study/reranker_train_save.py /root/autodl-tmp/reranker_train_save.py
sed -i 's/\r$//' /root/autodl-tmp/reranker_train_save.py
nohup $PY /root/autodl-tmp/reranker_train_save.py > /root/autodl-tmp/rr80k_save.log 2>&1 &
echo "rr save started $!"
sleep 15
tail -3 /root/autodl-tmp/rr80k_save.log

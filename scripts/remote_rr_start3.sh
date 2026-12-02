#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
for attempt in 1 2 3 4 5; do
  HF_ENDPOINT=https://hf-mirror.com $PY - <<'PY' && break
from huggingface_hub import snapshot_download
p = snapshot_download("BAAI/bge-reranker-base", local_dir="/root/autodl-tmp/bge-rr",
                      allow_patterns=["*.json", "*.bin", "*.model", "*.txt"])
print("model", p)
PY
  sleep 20
done
ls /root/autodl-tmp/bge-rr | head
cd /root/autodl-tmp
OMP_NUM_THREADS=4 nohup $PY reranker_train.py > rr_train.log 2>&1 &
echo "rr started $!"

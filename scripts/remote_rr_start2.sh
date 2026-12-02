#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/envs/cs/bin/python
if [ ! -d /root/autodl-tmp/bge-rr ]; then
  $PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("BAAI/bge-reranker-base", local_dir="/root/autodl-tmp/bge-rr",
                      allow_patterns=["*.json", "*.bin", "*.model", "*.txt"])
print("model", p)
PY
fi
cp -f /root/autodl-tmp/labels.jsonl /root/autodl-tmp/labels.jsonl 2>/dev/null || true
cd /root/autodl-tmp
OMP_NUM_THREADS=4 nohup $PY reranker_train.py > rr_train.log 2>&1 &
echo "rr started $!"
sleep 15
tail -3 rr_train.log

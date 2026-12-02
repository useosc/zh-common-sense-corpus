#!/usr/bin/env bash
cd /root/autodl-tmp
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/bin/python
$PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("BAAI/bge-reranker-base", local_dir="/root/autodl-tmp/bge-rr",
                      allow_patterns=["*.json", "*.bin", "*.model", "*.txt"])
print("model", p)
PY
ls -lh /root/autodl-tmp/bge-rr | tail -5
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

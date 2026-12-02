#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
HF_ENDPOINT=https://hf-mirror.com $PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3-Reranker-0.6B', local_dir='/root/autodl-tmp/qwen3rr',
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])
print('ok', p)
PY
du -sh /root/autodl-tmp/qwen3rr
nohup $PY /root/autodl-tmp/qwen3rr_eval.py --n 3000 --batch 8 > /root/autodl-tmp/qwen_eval.log 2>&1 &
echo "eval started $!"

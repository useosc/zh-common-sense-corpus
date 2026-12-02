#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
CS=/root/miniconda3/envs/cs/bin/python
# wait for fine-tuned reranker to be saved
for i in $(seq 1 240); do
  if [ -f /root/autodl-tmp/bge-rr80k/config.json ] && [ -f /root/autodl-tmp/bge-rr80k/pytorch_model.bin ]; then
    echo "model ready $(date +%H:%M:%S)"
    break
  fi
  sleep 30
done
sed -i 's/\r$//' data/scripts/rerank_parts.py
nohup $CS data/scripts/rerank_parts.py > logs/rerank.log 2>&1 &
echo "rerank loop started $!"
# upload model to HF (best effort)
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
$CS - <<'PY' || true
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('hellorobot/zh-common-sense-filter-reranker', repo_type='model', exist_ok=True)
api.upload_folder(folder_path='/root/autodl-tmp/bge-rr80k',
                  repo_id='hellorobot/zh-common-sense-filter-reranker')
print('model uploaded')
PY

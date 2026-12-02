#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'remote_start_[r]erank.sh' 2>/dev/null || true
sleep 2
CS=/root/miniconda3/envs/cs/bin/python
nohup $CS data/scripts/rerank_parts.py > logs/rerank.log 2>&1 &
echo "rerank started $!"
sleep 20
tail -3 logs/rerank.log
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
$CS - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('hellorobot/zh-common-sense-filter-reranker', repo_type='model', exist_ok=True)
api.upload_folder(folder_path='/root/autodl-tmp/bge-rr80k',
                  repo_id='hellorobot/zh-common-sense-filter-reranker')
print('model uploaded')
PY

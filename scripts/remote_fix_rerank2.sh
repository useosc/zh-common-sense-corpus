#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn pyarrow 2>&1 | tail -2
$PY -c "import torch, transformers, pyarrow; print('ok', torch.__version__, transformers.__version__, pyarrow.__version__)"
nohup $PY data/scripts/rerank_parts.py > logs/rerank.log 2>&1 &
echo "rerank started $!"
sleep 25
tail -3 logs/rerank.log
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
$PY - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('hellorobot/zh-common-sense-filter-reranker', repo_type='model', exist_ok=True)
api.upload_folder(folder_path='/root/autodl-tmp/bge-rr80k',
                  repo_id='hellorobot/zh-common-sense-filter-reranker')
print('model uploaded')
PY

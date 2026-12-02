#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
$PY - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('hellorobot/zh-common-sense-quality-labels', repo_type='dataset', exist_ok=True)
print('repo ready')
PY
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-quality-labels --dir data/hf_labels 2>&1 | tail -8

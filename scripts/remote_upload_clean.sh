#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
rm -rf data/processed/full/hf_meta
$PY - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('hellorobot/zh-common-sense-corpus-clean', repo_type='dataset', exist_ok=True)
print('repo ready')
PY
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-corpus-clean --dir data/processed/full 2>&1 | tail -5

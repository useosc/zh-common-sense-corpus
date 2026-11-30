#!/usr/bin/env bash
# Robust, resumable upload of the unique v3 dataset (HF 503-tolerant).
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p data/hf_upload_ds
cp -f data/processed/unique/*.parquet data/processed/unique/stats.json data/hf_upload_ds/ 2>/dev/null || true
cp -f docs/HF_DATASET_CARD_V3.md data/hf_upload_ds/README.md
(
  for attempt in 1 2 3 4 5; do
    echo "[$(date +%H:%M:%S)] upload attempt $attempt"
    $PY - <<'PY'
import os, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = "hellorobot/zh-common-sense-corpus-v3"
api.create_repo(repo, repo_type="dataset", exist_ok=True)
api.upload_large_folder(repo_id=repo, folder_path="data/hf_upload_ds", repo_type="dataset", num_workers=4)
print("UPLOAD_OK")
PY
    if [ $? -eq 0 ]; then echo "[$(date +%H:%M:%S)] DATASET_V3_OK"; exit 0; fi
    sleep 60
  done
  echo "[$(date +%H:%M:%S)] DATASET_V3_FAILED"
) > logs/nohup_upload_ds_v3.log 2>&1 &
echo "resumable upload started $!"

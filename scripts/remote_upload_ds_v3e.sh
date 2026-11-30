#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
mkdir -p data/hf_upload_ds
cp -f data/processed/unique/*.parquet data/processed/unique/stats.json data/hf_upload_ds/ 2>/dev/null || true
cp -f docs/HF_DATASET_CARD_V3.md data/hf_upload_ds/README.md
PY=/root/miniconda3/envs/cs/bin/python
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-corpus-v3 --dir data/hf_upload_ds \
  > logs/nohup_upload_ds_v3.log 2>&1 &
echo "resumable upload started $!"
sleep 5
tail -2 logs/nohup_upload_ds_v3.log

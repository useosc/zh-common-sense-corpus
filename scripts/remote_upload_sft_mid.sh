#!/usr/bin/env bash
# Upload SFT and mid-training corpora to HuggingFace (resumable uploader).
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python

mkdir -p data/hf_upload_sft data/hf_upload_mid
cp -f data/sft/*.parquet data/sft/stats.json data/hf_upload_sft/ 2>/dev/null || true
cp -f docs/HF_SFT_CARD.md data/hf_upload_sft/README.md
cp -f data/mid/*.parquet data/mid/stats.json data/hf_upload_mid/ 2>/dev/null || true
cp -f docs/HF_MID_CARD.md data/hf_upload_mid/README.md

$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-sft-v1 --dir data/hf_upload_sft \
  > logs/nohup_upload_sft.log 2>&1
echo "SFT upload exit $?"
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-mid-v1 --dir data/hf_upload_mid \
  > logs/nohup_upload_mid.log 2>&1
echo "MID upload exit $?"
tail -2 logs/nohup_upload_sft.log
tail -2 logs/nohup_upload_mid.log

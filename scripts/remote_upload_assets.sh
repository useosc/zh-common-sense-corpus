#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p data/hf_upload_logs
cp -f classifier/common_sense_lr.joblib data/hf_upload_logs/classifier_common_sense_lr.joblib 2>/dev/null || true
cp -f tokenizer/artifacts/tokenizer.json data/hf_upload_logs/tokenizer_v3.json 2>/dev/null || true
cp -f data/processed/unique/stats.json data/hf_upload_logs/corpus_v3_stats.json 2>/dev/null || true
cp -f data/sft/stats.json data/hf_upload_logs/sft_stats.json 2>/dev/null || true
cp -f data/mid/stats.json data/hf_upload_logs/mid_stats.json 2>/dev/null || true
cp -f data/tokenized_v3/meta.json data/hf_upload_logs/tokenized_v3_meta.json 2>/dev/null || true
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-logs --dir data/hf_upload_logs

#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p data/hf_upload_logs
cp -f eval/results/*.json data/hf_upload_logs/ 2>/dev/null || true
cp -f checkpoints/model_v3/metrics.jsonl data/hf_upload_logs/v3_metrics.jsonl 2>/dev/null || true
cp -f checkpoints/model_v3_mid/metrics.jsonl data/hf_upload_logs/v3_mid_metrics.jsonl 2>/dev/null || true
cp -f checkpoints/sft_v3/metrics.jsonl data/hf_upload_logs/v3_sft_metrics.jsonl 2>/dev/null || true
cp -f docs/11-sft-samples.md docs/12-training-recipes.md data/hf_upload_logs/ 2>/dev/null || true
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-logs --dir data/hf_upload_logs

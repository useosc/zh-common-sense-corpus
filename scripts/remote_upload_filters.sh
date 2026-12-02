#!/usr/bin/env bash
# Upload filter artifacts and study data to HF logs repo.
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p data/hf_upload_logs
cp -f classifier/tfidf_char.joblib classifier/quality_lr.joblib classifier/quality_ridge.joblib \
      classifier/meta.json data/hf_upload_logs/ 2>/dev/null || true
cp -f docs/16-data-plan.md docs/18-filter-validation.md data/hf_upload_logs/ 2>/dev/null || true
cp -f experiments/registry.jsonl data/hf_upload_logs/registry.jsonl 2>/dev/null || true
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-logs --dir data/hf_upload_logs

#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f cloud_run.sh 2>/dev/null || true
pkill -f "train/train.py" 2>/dev/null || true
sleep 1
git pull -q
mkdir -p classifier tokenizer/artifacts
/root/miniconda3/envs/cs/bin/pip install -q requests 2>&1 | tail -1
rm -rf data/processed/train-*.parquet data/processed/val-*.parquet data/processed/*.parquet data/tokenized_v2 checkpoints/model_v2_cloud
ls data/processed 2>/dev/null | head
echo READY

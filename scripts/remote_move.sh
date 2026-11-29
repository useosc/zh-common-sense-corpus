#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
mkdir -p data/processed
if [ -f /root/autodl-tmp/test_upload.parquet ]; then
  mv /root/autodl-tmp/test_upload.parquet data/processed/train-00000.parquet
fi
ls data/processed | head
echo ready

#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
tail -3 checkpoints/model_v2_cloud/metrics.jsonl 2>/dev/null
ls -lh checkpoints/model_v2_cloud 2>/dev/null | tail -3
tail -3 logs/nohup_train.log 2>/dev/null
nvidia-smi --query-gpu=memory.used --format=csv,noheader

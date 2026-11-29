#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== train log =="
tail -8 logs/nohup_train.log 2>/dev/null
echo "== metrics =="
tail -2 checkpoints/model_v2_cloud/metrics.jsonl 2>/dev/null
echo "== tokenized =="
ls -lh data/tokenized_v2/*.bin 2>/dev/null
echo "== gpu =="
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader

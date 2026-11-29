#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== procs =="
pgrep -af "train.py|upload_hf|cloud_train" | head -5
echo "== train tail =="
tail -5 logs/nohup_train.log 2>/dev/null
echo "== eval results =="
ls eval/results 2>/dev/null
echo "== files =="
ls -lh checkpoints/model_v2_cloud 2>/dev/null | tail -3

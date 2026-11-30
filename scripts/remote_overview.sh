#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== procs =="
pgrep -af "train_weighted|train/train.py|train_sft|remote_post_v3" | head -5
echo "== v3 metrics =="
tail -2 checkpoints/model_v3/metrics.jsonl 2>/dev/null
echo "== post log =="
tail -12 logs/nohup_post_v3.log 2>/dev/null
echo "== eval results =="
ls eval/results 2>/dev/null
echo "== checkpoints =="
ls -lh checkpoints/model_v3/best.pt checkpoints/model_v3_mid/best.pt checkpoints/sft_v3/best.pt 2>/dev/null
echo "== disk =="
df -h / | tail -1

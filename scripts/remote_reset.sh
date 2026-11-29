#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f cloud_run.sh 2>/dev/null || true
pkill -f "train/train.py" 2>/dev/null || true
sleep 2
git pull -q
mkdir -p classifier tokenizer/artifacts logs
ls -la classifier tokenizer/artifacts
echo "== log head =="
head -25 logs/nohup.log 2>/dev/null
echo "== git =="
git log --oneline -1

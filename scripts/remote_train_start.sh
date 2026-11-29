#!/usr/bin/env bash
# Start cloud training-only pipeline detached (data already uploaded).
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; [ -f /root/autodl-tmp/.env ] && . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f cloud_run.sh 2>/dev/null || true
pkill -f download_parallel 2>/dev/null || true
rm -rf data/sources/skypile
git pull -q
export PY=/root/miniconda3/envs/cs/bin/python
nohup bash scripts/cloud_train_only.sh > logs/nohup_train.log 2>&1 &
echo "started $!"
sleep 15
tail -12 logs/nohup_train.log
